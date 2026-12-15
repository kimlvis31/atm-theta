"""Opt-in offline HEAD/working-tree scheduler comparison.

ATM_RECOVERY_SCHEDULER_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
Complete source files execute unchanged in memory. Only executor and IPC edges
are memory-only fixtures; no real executor, network, database or temporary files.
The saturated-19 correctness case is never counted as a speed comparison.
"""
from collections import defaultdict
from concurrent.futures import Future
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import types
import unittest
import zipfile


START = 1797173700
PREFIX = '_BinanceAPIManager'


class OfflineExecutor:
    def __init__(self, allow_discovery=False):
        self.allow_discovery = allow_discovery
        self.submissions = []

    def submit(self, function, **kwargs):
        if not self.allow_discovery or function.__name__ != '__getBinanceVisionFiles':
            raise AssertionError('Unexpected executor submission; offline fixture is incomplete')
        future = Future()
        self.submissions.append((kwargs, future))
        return future


class RecordingIPC:
    def __init__(self):
        self.results = []

    def sendFARR(self, **kwargs):
        self.results.append(kwargs)

    def sendFAR(self, **kwargs):
        raise AssertionError('Unexpected delayed dispatch probe in offline benchmark')


def archive(target, rows=60):
    """Actual received ZIP shape, shared immutable bytes for both variants."""
    lines = []
    for index in range(rows):
        timestamp = START+index*60
        if target == 'kline':
            row = (timestamp*1000, 2, 3, 1, 2, 5, (timestamp+59)*1000, 10, 7, 2, 4, 0)
        else:
            stamp = datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            row = (stamp, 'RECOVERY', 10, 1000, 1.2, 1.2, 1.2, 1.2)
        lines.append(','.join(map(str, row)))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr('received.csv', '\n'.join(lines)+'\n')
    return buffer.getvalue()


def initialize(api_type):
    api = api_type.__new__(api_type)
    values = dict(binance_fetchRequests={}, binance_fetchRequests_ByStreamPoll=set(),
                  binance_fetchRequests_SymbolsByPriority={0: set(), 1: set(), 2: set()},
                  binance_firstOpenTSSearchQueue={}, binance_TWM_StreamingData={},
                  binance_fetchRequests_currentTarget=None, binance_fetchRequests_dmCausePause=False,
                  binance_fetchBlock=False, binance_fetchRetryAfter=0,
                  binance_visionExecutor=OfflineExecutor())
    for name, value in values.items():
        setattr(api, PREFIX+'__'+name, value)
    api.ipcA = RecordingIPC()
    api._BinanceAPIManager__initializeFetchDispatchState()
    api._BinanceAPIManager__binance_fetchTaskHandlers = {
        ('VISION', target): getattr(api, PREFIX+'__handleFetchTask_VISION_'+target)
        for target in ('kline', 'metric')}
    return api


def register(api, symbol, target, request_id, recovery=False, cause='dm', priority=2):
    streams = api._BinanceAPIManager__binance_TWM_StreamingData
    streams.setdefault(symbol, dict(fetchPriority=priority, klines=dict(buffer=[], waitingFetch=True),
                                    metrics=dict(buffer=[], waitingFetch=True)))
    api._BinanceAPIManager__addFetchRequest(symbol, target, cause, dict(
        requestID=request_id, fetchTargetRangeType='timestamp',
        fetchTargetRanges=[(START, START+3599)], recentRecovery=recovery))
    return api._BinanceAPIManager__binance_fetchRequests[symbol][(target, cause)][-1]


def formatted(target):
    if target == 'kline':
        return [(START+i*60, START+i*60+59, 2., 3., 1., 2., 7, 5., 10., 2., 4., True, 1)
                for i in range(60)]
    return [(START+i*60, START+i*60+59, 10., 1000., 1.2, True, 1) for i in range(60)]


def fixture(api_type, payloads, scope):
    api = initialize(api_type)
    futures = []
    expected = {}
    for index, (symbol, target) in enumerate((('GENERAL', 'kline'), ('RECOVERY', 'metric'))):
        request = register(api, symbol, target, index+1, recovery=index == 1, priority=0)
        request['_status'] = 'handleTasks'
        tasks = []
        count = 19 if scope == 'formatted_19' and index == 0 else 9
        for _ in range(count):
            task = dict(source='VISION', fetchTarget=('offline.zip', [(START, START+3599)]), dummyFill=False)
            if scope == 'formatted_19':
                task.update(status='formatted', data=[formatted(target)])
            else:
                future = Future()
                if scope != 'waiting_scheduler':
                    future.set_result(payloads[target])
                futures.append(future)
                task.update(status='waitingResult', future=future)
            tasks.append(task)
        request['_tasks'] = tasks
        expected[index+1] = (target, count*60)
    # Fifty historical symbols and 2,400 background tasks, plus a live stream.
    # Only 18 download futures are outstanding in the waiting/received-ZIP cases.
    # Lower-priority queues are scanned by the real recovery scheduler/counting code.
    for index in range(48):
        for offset, target in enumerate(('kline', 'metric')):
            request_id = 100+index*2+offset
            request = register(api, f'SYMBOL{index:02d}', target, request_id)
            request['_status'] = 'handleTasks'
            request['_tasks'] = [dict(source='VISION', status='formatted',
                                      fetchTarget=('offline.zip', [(START, START+3599)]),
                                      data=[formatted(target)]) for _ in range(25)]
            expected[request_id] = (target, 1500)
    live = register(api, 'LIVE', 'kline', 999, cause='stream', priority=0)
    live['_status'] = 'handleTasks'
    live['_tasks'] = [dict(source='VISION', status='formatted',
                           fetchTarget=('offline.zip', [(START, START+3599)]), data=[formatted('kline')])]
    return api, futures, expected


def acknowledge(api, offset):
    results = api.ipcA.results
    ids = [item['functionResult']['dispatchID'] for item in results[offset:]
           if 'dispatchID' in item['functionResult']]
    api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', ids)
    return len(results)


def result_signature(test, api, expected):
    rows = defaultdict(list)
    complete = defaultdict(int)
    for item in api.ipcA.results:
        test.assertEqual(item['targetProcess'], 'DATAMANAGER')
        result = item['functionResult']
        request_id = item['requestID']
        test.assertEqual(result['target'], expected[request_id][0])
        test.assertEqual(result['status'], 'complete' if item['complete'] else 'fetching')
        if result['data']:
            test.assertEqual(result['fetchedRange'], [result['data'][0][0], result['data'][-1][1]])
        rows[request_id].extend(result['data'])
        complete[request_id] += int(item['complete'])
    test.assertEqual(set(rows), set(expected))
    for request_id, (_, count) in expected.items():
        test.assertEqual(len(rows[request_id]), count)
        test.assertEqual(complete[request_id], 1)
        test.assertEqual([row[0] for row in rows[request_id]], [START+i*60 for i in range(60)]*(count//60))
    test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
    test.assertFalse(api._BinanceAPIManager__fetchDispatches)
    return dict(rows=sorted(rows.items()), stream=api._BinanceAPIManager__binance_TWM_StreamingData['LIVE']['klines']['buffer'])


def regression_checks(test, variants, payloads):
    reports = []
    for same_queue in (False, True):
        for name, api_type in variants.items():
            api = initialize(api_type)
            api._BinanceAPIManager__binance_visionExecutor = OfflineExecutor(allow_discovery=True)
            symbol, target = ('RECOVERY', 'metric') if same_queue else ('GENERAL', 'kline')
            owner = register(api, symbol, target, 1)
            owner['_status'] = 'handleTasks'
            futures = []
            owner['_tasks'] = []
            for _ in range(19):
                future = Future()
                future.set_result(payloads[target])
                futures.append(future)
                owner['_tasks'].append(dict(source='VISION', status='waitingResult', future=future,
                                            fetchTarget=('offline.zip', [(START, START+3599)]), dummyFill=False))
            recovery = register(api, 'RECOVERY', 'metric', 2, recovery=True)
            calls, offset = 0, 0
            for _ in range(8):
                api._BinanceAPIManager__processFetchRequests()
                offset = acknowledge(api, offset)
                calls += 1
                if api._BinanceAPIManager__binance_visionExecutor.submissions:
                    break
            delivered = sum(len(item['functionResult']['data']) for item in api.ipcA.results)
            submissions = len(api._BinanceAPIManager__binance_visionExecutor.submissions)
            test.assertTrue(all(not future.cancelled() for future in futures))
            if name == 'candidate':
                test.assertEqual(delivered, 19*60, 'Saturated owner must drain all received rows')
                test.assertTrue(all(task['status'] == 'complete' for task in owner['_tasks']))
                test.assertEqual((recovery['_status'], submissions), ('GBVF_waiting', 1))
            reports.append(dict(case='saturated_19_same_queue' if same_queue else 'saturated_19_other_symbol',
                                variant=name, bounded_ticks=calls, delivered_rows=delivered,
                                recovery_state=recovery['_status'], discovery_submissions=submissions,
                                excluded_from_speed_ratios=True))
    # Reproduce the observed priority mismatch: alternating BNB/ZEC selection
    # never visits lower-priority UNI, although UNI owns all 19 finished futures.
    # The two aggTrade futures from the live incident use kline ZIPs here so the
    # existing offline parser fixture can exercise real handling and dispatch.
    for name, api_type in variants.items():
        api = initialize(api_type)
        executor = OfflineExecutor(allow_discovery=True)
        api._BinanceAPIManager__binance_visionExecutor = executor
        recovery = register(api, 'BNB', 'metric', 1, recovery=True, priority=1)
        general = register(api, 'ZEC', 'kline', 2, priority=0)
        owners, futures = {}, []
        for target, count, request_id in (('metric', 17, 3), ('kline', 2, 4)):
            owner = register(api, 'UNI', target, request_id, priority=2)
            owner['_status'] = 'handleTasks'
            owner['_tasks'] = []
            for _ in range(count):
                future = Future()
                future.set_result(payloads[target])
                futures.append(future)
                owner['_tasks'].append(dict(source='VISION', status='waitingResult', future=future,
                                            fetchTarget=('offline.zip', [(START, START+3599)]), dummyFill=False))
            owners[target] = owner
        trace, offset = [], 0
        for tick in range(1, 9):
            api._BinanceAPIManager__processFetchRequests()
            offset = acknowledge(api, offset)
            completed = {target: sum(task['status'] == 'complete' for task in owner['_tasks'])
                         for target, owner in owners.items()}
            trace.append(dict(tick=tick, completed_owner_tasks=completed,
                              reclaimed_future_slots=sum(task.get('future') is None
                                                         for owner in owners.values() for task in owner['_tasks']),
                              discovery_symbols=[params['symbol'] for params, _ in executor.submissions],
                              recovery_state=recovery['_status'], general_state=general['_status'],
                              delivered_rows=sum(len(item['functionResult']['data']) for item in api.ipcA.results)))
            if name == 'candidate' and tick == 1:
                test.assertEqual((completed, len(executor.submissions)), ({'metric': 0, 'kline': 0}, 0))
            if name == 'candidate' and tick == 2:
                test.assertEqual(completed, {'metric': 0, 'kline': 2}, 'Second turn must reclaim one UNI owner')
                test.assertEqual(len(executor.submissions), 0)
                test.assertEqual(trace[-1]['delivered_rows'], 120)
                test.assertEqual(general['_status'], 'pending')
            if name == 'candidate' and tick == 3:
                test.assertEqual(completed, {'metric': 0, 'kline': 2})
                test.assertEqual(trace[-1]['discovery_symbols'], ['BNB'])
                test.assertEqual(recovery['_status'], 'GBVF_waiting')
                test.assertIs(recovery['_GBVFFuture'], executor.submissions[0][1])
                test.assertEqual(general['_status'], 'pending')
        test.assertTrue(all(future.done() and not future.cancelled() for future in futures))
        reports.append(dict(case='saturated_19_unselected_lower_priority_owner', variant=name,
                            priorities={'ZEC': 0, 'BNB': 1, 'UNI': 2}, initial_finished_futures=19,
                            head_stall_reproduced=(trace[-1]['reclaimed_future_slots'] == 0
                                                   and not trace[-1]['discovery_symbols']) if name == 'head' else None,
                            bounded_ticks=8, trace=trace, excluded_from_speed_ratios=True,
                            limitation='Live incident UNI metric 17 + aggTrade 2; offline fixture uses metric 17 + kline 2 with real ZIP parsers and dispatch'))
    # A failed Future and malformed received ZIP follow the unchanged error paths.
    # No exception masking is installed around production handlers.
    for failure in ('future_exception', 'malformed_zip'):
        observations = []
        for name, api_type in variants.items():
            api = initialize(api_type)
            request = register(api, 'RECOVERY', 'metric', 1, recovery=True)
            request['_status'] = 'handleTasks'
            future = Future()
            if failure == 'future_exception':
                future.set_exception(RuntimeError('offline received-future failure'))
            else:
                future.set_result(b'invalid-received-zip')
            task = dict(source='VISION', status='waitingResult', future=future,
                        fetchTarget=('offline.zip', [(START, START+3599)]), dummyFill=False)
            request['_tasks'] = [task]
            expected_error = RuntimeError if failure == 'future_exception' else zipfile.BadZipFile
            with test.assertRaises(expected_error):
                api._BinanceAPIManager__processFetchRequests()
            test.assertFalse(future.cancelled())
            test.assertFalse(api.ipcA.results)
            observations.append((task['status'], task.get('future') is future,
                                 api._BinanceAPIManager__fetchDispatchRows))
        test.assertEqual(*observations)
        reports.append(dict(case=failure, identical_error_and_state=True))
    return reports


class RecoverySchedulerSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RECOVERY_SCHEDULER_SPEED') == '1',
                         'Explicit offline recovery scheduler A/B benchmark required')
    def test_head_and_candidate_speed(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        root = Path(__file__).resolve().parents[2]
        source_path = root/'src/live/core/exchange/binance_api.py'
        head = subprocess.check_output(['git', '-C', str(root), 'show',
                                        'HEAD:src/live/core/exchange/binance_api.py'])
        candidate = source_path.read_bytes()
        variants = {}
        for name, source in (('head', head), ('candidate', candidate)):
            module = types.ModuleType('_recovery_scheduler_'+name)
            module.__file__ = str(source_path)
            exec(compile(source, str(source_path)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module.BinanceAPIManager
        payloads = {target: archive(target) for target in ('kline', 'metric')}
        print(json.dumps(dict(event='recovery_scheduler_sources',
                              head_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
                              head_sha256=hashlib.sha256(head).hexdigest(),
                              candidate_sha256=hashlib.sha256(candidate).hexdigest(),
                              payload_sha256={key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()},
                              scope='Unchanged scheduler/handlers/ZIP parse/dispatch and ACK; in-memory IPC, no transport, network or DB; fixture creation and validation excluded; GC enabled'), sort_keys=True), flush=True)
        print('ATM_RECOVERY_SCHEDULER_REGRESSION_JSON '+json.dumps(
            regression_checks(self, variants, payloads), sort_keys=True), flush=True)
        reports = []
        for scope in ('waiting_scheduler', 'received_zip_18', 'formatted_19'):
            samples = defaultdict(list)
            signatures = {}
            ticks = defaultdict(list)
            for iteration in range(11):
                order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
                for name in order:
                    api, futures, expected = fixture(variants[name], payloads, scope)
                    process = api._BinanceAPIManager__processFetchRequests
                    calls, offset = 0, 0
                    started = time.perf_counter_ns()
                    if scope == 'waiting_scheduler':
                        # First tick drains the live stream; remaining ticks select/poll
                        # actual incomplete download futures without changing any logic.
                        for _ in range(500):
                            process()
                            calls += 1
                    else:
                        while api._BinanceAPIManager__binance_fetchRequests and calls < 20000:
                            process()
                            offset = acknowledge(api, offset)
                            calls += 1
                    elapsed = time.perf_counter_ns()-started
                    self.assertTrue(all(not future.cancelled() for future in futures))
                    if scope == 'waiting_scheduler':
                        self.assertEqual(len(api._BinanceAPIManager__binance_TWM_StreamingData['LIVE']['klines']['buffer']), 60)
                        self.assertFalse(api.ipcA.results)
                        self.assertEqual(sum(not future.done() for future in futures), 18)
                        signature = dict(calls=calls, waiting_futures=18, stream_rows=60, dispatch_rows=0)
                    else:
                        self.assertFalse(api._BinanceAPIManager__binance_fetchRequests, 'Bounded loop exhausted; no speed result for a stalled path')
                        signature = result_signature(self, api, expected)
                    if scope not in signatures:
                        signatures[scope] = signature
                    self.assertEqual(signature, signatures[scope], name+' output differs for '+scope)
                    if iteration:
                        samples[name].append(elapsed)
                        ticks[name].append(calls)
            summary = {name: dict(sample_count=len(values), mean_ns=statistics.mean(values),
                                  median_ns=statistics.median(values), raw_ns=values, scheduler_ticks=ticks[name])
                       for name, values in samples.items()}
            mean_ratio = summary['candidate']['mean_ns']/summary['head']['mean_ns']
            median_ratio = summary['candidate']['median_ns']/summary['head']['median_ns']
            rows_per_sample = 60 if scope == 'waiting_scheduler' else sum(count for _, count in expected.values())+60
            for name in summary:
                summary[name]['mean_rows_per_second'] = rows_per_sample*1e9/summary[name]['mean_ns']
                summary[name]['median_rows_per_second'] = rows_per_sample*1e9/summary[name]['median_ns']
            reports.append(dict(scope=scope, warmups_per_variant=1, samples=summary,
                                candidate_over_head_mean=mean_ratio, candidate_over_head_median=median_ratio,
                                identical_output=True, rows_per_sample=rows_per_sample,
                                rollback_required=mean_ratio >= 1.1 or median_ratio >= 1.1))
        print('ATM_RECOVERY_SCHEDULER_SPEED_JSON '+json.dumps(reports, sort_keys=True), flush=True)
        for report in reports:
            self.assertFalse(report['rollback_required'],
                             report['scope']+': candidate is at least 10% slower by mean or median; rollback required')
