"""Opt-in offline HEAD/working-tree scheduler comparison.

ATM_RECOVERY_SCHEDULER_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_VISION_SWITCH_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_METRIC_LANES_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_RECOVERY_HOL_REGRESSION=after python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_FIRST_OPEN_REGRESSION=after python tests/run_tests.py test_live_recovery_scheduler_speed --case FirstOpenMetricRegression.test_first_open_does_not_starve_51_metric_polls_and_dm --case FirstOpenMetricRegression.test_first_open_timeout_retries_next_minute_and_empty_listing_next_hour
ATM_FIRST_OPEN_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed --case FirstOpenMetricRegression.test_same_work_main_and_full_metric_path_speed
ATM_RECENT_METRIC_FAIRNESS=1 python tests/run_tests.py test_live_recovery_scheduler_speed --case RecentMetricFairnessRegression.test_newer_recent_metrics_do_not_starve_older_request_when_pair_slot_reopens
ATM_RECENT_METRIC_FAIRNESS_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed --case RecentMetricFairnessRegression.test_contended_recent_metrics_same_work_speed
ATM_FIRST_OPEN_BASELINE overrides the pinned pre-change commit SHA.
Use ATM_RECOVERY_HOL_REGRESSION=before before applying the production correction.
ATM_SCHEDULER_SAMPLES selects measured samples for either mode (default 10; 10-60).
Complete source files execute unchanged in memory. Only executor and IPC edges
are memory-only fixtures; no real executor, network, database or temporary files.
The saturated-19 correctness case is never counted as a speed comparison.
Metric lanes use ATM_METRIC_LANES_SAMPLES (default 40; 40-200 paired trials).
"""
from collections import defaultdict
from concurrent.futures import Future
from datetime import datetime, timezone
import hashlib
import gc
import io
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import types
import unittest
from unittest.mock import patch
import zipfile


START = 1797173700
PREFIX = '_BinanceAPIManager'
RECOVERY_BASELINE = '2b00f2790ee3b55ee68959756a5682f4da7b1ad7'


def scheduler_sample_count():
    try:
        count = int(os.environ.get('ATM_SCHEDULER_SAMPLES', '10'))
    except ValueError as error:
        raise ValueError('ATM_SCHEDULER_SAMPLES must be an integer from 10 to 60') from error
    if not 10 <= count <= 60:
        raise ValueError('ATM_SCHEDULER_SAMPLES must be an integer from 10 to 60')
    return count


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


class SwitchExecutor:
    """Download edge only; every submitted Future starts running, without threads."""
    def __init__(self):
        self.submissions = []

    def submit(self, function, **kwargs):
        if function.__name__ != '__downloadBinanceVisionFile' or kwargs != {'file': 'offline.zip'}:
            raise AssertionError('Unexpected submission in offline switch benchmark')
        future = Future()
        future.set_running_or_notify_cancel()
        self.submissions.append((kwargs, future))
        return future


def archive(target, rows=60, start=START):
    """Actual received ZIP shape, shared immutable bytes for both variants."""
    lines = []
    for index in range(rows):
        timestamp = start+index*60
        if target == 'kline':
            row = (timestamp*1000, 2, 3, 1, 2, 5, (timestamp+59)*1000, 10, 7, 2, 4, 0)
        elif target == 'aggTrade':
            row = (index, 2, 5, index*2, index*2+1, timestamp*1000, 'true' if index % 2 else 'false')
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
        for target in ('kline', 'aggTrade', 'metric')}
    return api


def register(api, symbol, target, request_id, recovery=False, cause='dm', priority=2, fetch_ranges=None):
    streams = api._BinanceAPIManager__binance_TWM_StreamingData
    streams.setdefault(symbol, dict(fetchPriority=priority, klines=dict(buffer=[], waitingFetch=True),
                                    metrics=dict(buffer=[], waitingFetch=True)))
    api._BinanceAPIManager__addFetchRequest(symbol, target, cause, dict(
        requestID=request_id, fetchTargetRangeType='timestamp',
        fetchTargetRanges=[(START, START+3599)] if fetch_ranges is None else fetch_ranges,
        recentRecovery=recovery))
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
            if tick == 1:
                test.assertEqual((completed, len(executor.submissions)), ({'metric': 0, 'kline': 0}, 0))
            if tick == 2:
                test.assertEqual(completed, {'metric': 0, 'kline': 2}, 'Second turn must reclaim one UNI owner')
                test.assertEqual(len(executor.submissions), 0)
                test.assertEqual(trace[-1]['delivered_rows'], 120)
                test.assertEqual(general['_status'], 'pending')
            if tick == 3:
                test.assertEqual(completed, {'metric': 0, 'kline': 2})
                test.assertEqual(trace[-1]['discovery_symbols'], ['BNB'])
                test.assertEqual(recovery['_status'], 'GBVF_waiting')
                test.assertIs(recovery['_GBVFFuture'], executor.submissions[0][1])
                test.assertEqual(general['_status'], 'pending')
        test.assertTrue(all(future.done() and not future.cancelled() for future in futures))
        reports.append(dict(case='saturated_19_unselected_lower_priority_owner', variant=name,
                            priorities={'ZEC': 0, 'BNB': 1, 'UNI': 2}, initial_finished_futures=19,
                            legacy_saturated_stall_reproduced=(trace[-1]['reclaimed_future_slots'] == 0
                                                              and not trace[-1]['discovery_symbols']),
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


def recovery_variants():
    root = Path(__file__).resolve().parents[2]
    source_path = root/'src/live/core/exchange/binance_api.py'
    head = subprocess.check_output(['git', '-C', str(root), 'show',
                                    RECOVERY_BASELINE+':src/live/core/exchange/binance_api.py'])
    candidate = source_path.read_bytes()
    variants = {}
    for name, source in (('head', head), ('candidate', candidate)):
        module = types.ModuleType('_recovery_scheduler_'+name)
        module.__file__ = str(source_path)
        exec(compile(source, str(source_path)+'@'+name, 'exec'), module.__dict__)
        variants[name] = module.BinanceAPIManager
    return variants, dict(head_commit=RECOVERY_BASELINE, head_sha256=hashlib.sha256(head).hexdigest(),
                          candidate_sha256=hashlib.sha256(candidate).hexdigest())


class RecoveryHOLExecutor:
    """Only the download edge is substituted; delivery happens between scheduler turns."""
    def __init__(self, payloads):
        self.payloads = payloads
        self.submissions = []

    def submit(self, function, **kwargs):
        if function.__name__ != '__downloadBinanceVisionFile' or set(kwargs) != {'file'}:
            raise AssertionError('Unexpected executor operation in recovery HOL fixture')
        if kwargs['file'] not in self.payloads:
            raise AssertionError('Unknown offline Vision file')
        future = Future()
        future.set_running_or_notify_cancel()
        self.submissions.append((kwargs, future))
        return future


class RecoveryHOLClient:
    """Received REST response edge; the original REST parser/throttle remain active."""
    def __init__(self, expected_ranges):
        self.expected_ranges = expected_ranges
        self.calls = []

    def response(self, endpoint, kwargs):
        begin, end = kwargs['startTime']//1000, kwargs['endTime']//1000
        if (begin, end) not in self.expected_ranges:
            raise AssertionError('Unexpected offline REST range')
        if kwargs != dict(symbol='BANDUSDT', period='5m', startTime=begin*1000,
                          endTime=end*1000, limit=500):
            raise AssertionError('Unexpected offline REST request: '+repr(kwargs))
        self.calls.append(endpoint)
        if endpoint == 'OI':
            return [dict(timestamp=stamp*1000, sumOpenInterest='10', sumOpenInterestValue='1000')
                    for stamp in range(begin, end+1, 300)]
        return [dict(timestamp=stamp*1000, longShortRatio='1.2')
                for stamp in range(begin, end+1, 300)]

    def futures_open_interest_hist(self, **kwargs):
        return self.response('OI', kwargs)

    def futures_global_longshort_ratio(self, **kwargs):
        return self.response('LS', kwargs)


def recent_recovery_hol_checks(test, variants, mode='after'):
    from common import constants
    reports = []
    # Actual task formation uses the current 28-day REST cutoff. These fixed
    # offsets keep both variants on the same side of it without replacing time.
    today = int(time.time())//86400*86400
    cases = dict(vision4_rest=([-5, -4, -3, -2, -1], 4, 0),
                 vision3_rest2=([-6, -5, -4, -2, -1], 3, 0),
                 vision2_dummy2_rest=([-35, -34, -32, -30, -1], 2, 2))
    for case, (days, vision_count, dummy_count) in cases.items():
        rest_count = 5-vision_count-dummy_count
        ranges = [(today+day*86400, today+day*86400+3599) for day in days]
        files = ['offline/BANDUSDT-metrics-'+datetime.fromtimestamp(begin, timezone.utc).strftime('%Y-%m-%d')+'.zip'
                 for begin, _ in ranges[:vision_count]]
        payloads = {file: archive('metric', start=ranges[index][0]) for index, file in enumerate(files)}
        for name, api_type in variants.items():
            api = initialize(api_type)
            executor = RecoveryHOLExecutor(payloads)
            client = RecoveryHOLClient(ranges[-rest_count:])
            api._BinanceAPIManager__binance_visionExecutor = executor
            api._BinanceAPIManager__binance_client_default = client
            api.config_BinanceAPI = dict(rateLimitIPSharingNumber=1, print_Update=False, print_Warning=False)
            api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
                'REQUEST_WEIGHT': [dict(limit=2400, interval_sec=60, tracker_usedLimit=0)]}
            api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = set()
            api._BinanceAPIManager__binance_createdOrders = {}
            api._BinanceAPIManager__binance_fetchTaskHandlers[('REST', 'metric')] = api._BinanceAPIManager__handleFetchTask_REST_metric
            recent = register(api, 'BANDUSDT', 'metric', 763, recovery=True, priority=0, fetch_ranges=ranges)
            # Discovery has returned. All five tasks are created by the original
            # generator inside processFetchRequests; no task handler is replaced
            # and no task status is changed by the fixture after this entry.
            recent['_status'] = 'generateTasks'
            recent['_GBVFResult'] = files
            owner = register(api, 'SATURATED_OWNER', 'kline', 764, priority=2)
            owner['_status'] = 'handleTasks'
            owner_futures = [Future() for _ in range(19)]
            for future in owner_futures:
                future.set_running_or_notify_cancel()
            owner['_tasks'] = [dict(source='VISION', status='waitingResult', future=future,
                                    dummyFill=False, fetchTarget=('offline.zip', [(START, START+3599)]))
                              for future in owner_futures]
            trace, offset, peak_rows = [], 0, 0

            def step(stage):
                nonlocal offset, peak_rows
                api._BinanceAPIManager__processFetchRequests()
                futures = api._BinanceAPIManager__countRecoveryOutstandingFutures()
                test.assertLessEqual(futures, 19, 'Global Vision slots must remain capped at 19')
                rows = api._BinanceAPIManager__fetchDispatchRows
                peak_rows = max(peak_rows, rows)
                test.assertLessEqual(rows, 14400)
                dispatch_ids = [result['functionResult']['dispatchID'] for result in api.ipcA.results[offset:]
                                if 'dispatchID' in result['functionResult']]
                api._BinanceAPIManager__far_acknowledgeMarketDataFetch('UNAUTHORIZED', dispatch_ids)
                test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, rows)
                offset = acknowledge(api, offset)
                test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
                test.assertFalse(api._BinanceAPIManager__fetchDispatches)
                trace.append(dict(stage=stage, statuses=[task['status'] for task in recent['_tasks']],
                                  future_slots=futures, download_submissions=len(executor.submissions),
                                  recent_rows=sum(len(result['functionResult']['data']) for result in api.ipcA.results
                                                  if result['requestID'] == 763)))

            step('saturated_entry')
            tasks = recent['_tasks']
            test.assertEqual(len(tasks), 5)
            blocked = ['pending']*vision_count+['formatted']*dummy_count+(
                ['pending']*rest_count if dummy_count else ['formatted']+['pending']*(rest_count-1))
            test.assertEqual([task['status'] for task in tasks], blocked)
            test.assertEqual([task['source'] for task in tasks], ['VISION']*(vision_count+dummy_count)+['REST']*rest_count)
            test.assertEqual(client.calls, [] if dummy_count else ['OI', 'LS'])
            test.assertFalse(executor.submissions)
            for _ in range(3):
                step('saturated_wait')
            test.assertEqual([task['status'] for task in tasks], blocked)
            test.assertFalse(api.ipcA.results)

            api._BinanceAPIManager__far_pauseMarketDataFetch('DATAMANAGER')
            for _ in range(2):
                step('paused_saturated')
            test.assertEqual([task['status'] for task in tasks], blocked)
            test.assertFalse(api.ipcA.results)
            test.assertFalse(executor.submissions)
            api._BinanceAPIManager__far_continueMarketDataFetch('DATAMANAGER')

            # Complete the existing owner Futures at the executor edge. Real
            # reclaim/handlers must free all slots before we diagnose the HOL.
            owner_payload = archive('kline')
            for future in owner_futures:
                future.set_result(owner_payload)
            for _ in range(4):
                step('reclaim_finished_owner')
                if all(task['status'] == 'complete' for task in owner['_tasks']):
                    break
            test.assertTrue(all(task['status'] == 'complete' for task in owner['_tasks']))
            test.assertEqual(sum(len(result['functionResult']['data']) for result in api.ipcA.results
                                 if result['requestID'] == 764), 19*60)
            test.assertEqual(api._BinanceAPIManager__countRecoveryOutstandingFutures(), 0)
            test.assertEqual([task['status'] for task in tasks], blocked)

            stuck = name == 'head' or mode == 'before'
            for _ in range(32 if stuck else 128):
                if not api._BinanceAPIManager__binance_fetchRequests:
                    break
                step('slots_available')
                for kwargs, future in executor.submissions:
                    if not future.done():
                        future.set_result(payloads[kwargs['file']])
                if (not stuck and getattr(api, PREFIX+'__metricRESTThrottle', {}).get('blocked') == 'dm_pair_spacing'):
                    # Real DM REST pairs retain their one-second spacing. This
                    # correctness fixture is excluded from measured speed paths.
                    time.sleep(.025)
            recent_results = [result for result in api.ipcA.results if result['requestID'] == 763]
            if stuck:
                test.assertEqual([task['status'] for task in tasks], blocked)
                test.assertFalse(executor.submissions)
                test.assertFalse(recent_results)
                test.assertEqual(api._BinanceAPIManager__recentRecoveryPending, 1)
                test.assertEqual(api._BinanceAPIManager__countRecoveryOutstandingFutures(), 0)
            else:
                test.assertFalse(api._BinanceAPIManager__binance_fetchRequests, 'Five-task recovery did not finish')
                test.assertTrue(all(task['status'] == 'complete' for task in tasks))
                test.assertEqual(api._BinanceAPIManager__recentRecoveryPending, 0)
                test.assertEqual(len(executor.submissions), vision_count)
                test.assertEqual(client.calls, ['OI', 'LS']*rest_count)
                expected = [(stamp, stamp+59, None, None, None, True, constants.FORMATTEDDATATYPE_DUMMY)
                            if vision_count <= index < vision_count+dummy_count else
                            (stamp, stamp+59, 10., 1000., 1.2, True, constants.FORMATTEDDATATYPE_FETCHED)
                            for index, (begin, end) in enumerate(ranges) for stamp in range(begin, end+1, 60)]
                test.assertEqual([row for result in recent_results for row in result['functionResult']['data']], expected)
                test.assertEqual([result['complete'] for result in recent_results], [False]*4+[True])
                test.assertEqual([result['functionResult']['status'] for result in recent_results], ['fetching']*4+['complete'])
                test.assertTrue(all(result['targetProcess'] == 'DATAMANAGER' for result in recent_results))
                test.assertTrue(all(result['functionResult']['target'] == 'metric' for result in recent_results))
                test.assertEqual([result['functionResult']['fetchedRange'] for result in recent_results],
                                 [list(item) for item in ranges])
            test.assertTrue(all(future.done() and not future.cancelled() for future in owner_futures))
            test.assertTrue(all(future.done() and not future.cancelled() for _, future in executor.submissions))
            reports.append(dict(case=case, variant=name, incident_symbol='BANDUSDT', incident_request_id=763,
                                incident_serial=56, task_count=5, initial_global_future_slots=19,
                                baseline_hol_reproduced=stuck, mode=mode, peak_unacknowledged_rows=peak_rows,
                                trace=trace, excluded_from_speed_ratios=True))
    return reports


def switch_sample(test, api_type, payload, state):
    api = initialize(api_type)
    executor = SwitchExecutor()
    api._BinanceAPIManager__binance_visionExecutor = executor
    api._BinanceAPIManager__recentRecoveryPending = 0
    request = register(api, 'ETHUSDT', 'aggTrade', 1)
    api._BinanceAPIManager__binance_TWM_StreamingData['ETHUSDT'].update(quantityPrecision=3, quotePrecision=2)
    request['_status'] = 'handleTasks'
    task = dict(source='VISION', status='pending', dummyFill=False,
                fetchTarget=('offline.zip', [(START, START+3599)]))
    request['_tasks'] = [task]
    process = api._BinanceAPIManager__processFetchRequests
    elapsed, calls, offset = 0, 0, 0

    def step():
        nonlocal elapsed, calls, offset
        started = time.perf_counter_ns()
        process()
        offset = acknowledge(api, offset)
        duration = time.perf_counter_ns()-started
        elapsed += duration
        calls += 1
        return duration

    step()  # Establish DM ownership through the unchanged scheduler/download handler.
    test.assertEqual(len(executor.submissions), 1)
    original = executor.submissions[0][1]
    test.assertIs(task['future'], original)
    preemption_ns, first_resume_ns, retained = None, None, None
    if state != 'no_preemption':
        if state == 'done':
            original.set_result(payload)
        poll = register(api, 'ETHUSDT', 'kline', 2, cause='poll')
        poll['_status'] = 'handleTasks'
        poll['_tasks'] = [dict(source='VISION', status='formatted',
                               fetchTarget=('offline.zip', [(START, START+3599)]),
                               data=[formatted('kline')])]
        # Both variants do the same poll handling; this includes the real cancel
        # attempt on the running/done DM Future, but no DM ZIP parsing.
        preemption_ns = step()
        retained = task.get('future') is original
        test.assertFalse(original.cancelled())
        test.assertNotIn(('kline', 'poll'), api._BinanceAPIManager__binance_fetchRequests['ETHUSDT'])
        first_resume_ns = step()
        # The first return may parse/dispatch in one variant and resubmit in the
        # other. Report it as a reference only, never as equivalent-work speed.
    # Supply identical ZIP bytes at the executor edge, outside measured work.
    # HEAD's duplicate and the detached original are both completed, without
    # executing the real download function or replacing production handlers.
    for _, future in executor.submissions:
        if not future.done():
            future.set_result(payload)
    for _ in range(8):
        if not api._BinanceAPIManager__binance_fetchRequests:
            break
        step()
    test.assertFalse(api._BinanceAPIManager__binance_fetchRequests, 'Bounded switch path stalled')
    test.assertEqual(api._BinanceAPIManager__recentRecoveryPending, 0)
    test.assertTrue(all(future.done() and not future.cancelled() for _, future in executor.submissions))
    test.assertEqual(len(api.ipcA.results), 1)
    result = api.ipcA.results[0]
    test.assertEqual((result['requestID'], result['targetProcess'], result['complete']),
                     (1, 'DATAMANAGER', True))
    response = result['functionResult']
    test.assertEqual((response['target'], response['status'], response['fetchedRange']),
                     ('aggTrade', 'complete', [START, START+3599]))
    test.assertEqual([row[0] for row in response['data']], [START+i*60 for i in range(60)])
    test.assertTrue(all(row[2:8] == ((5., 0., 2, 0, 10., 0.) if index % 2 == 0
                                   else (0., 5., 0, 2, 0., 10.))
                        for index, row in enumerate(response['data'])))
    test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
    test.assertFalse(api._BinanceAPIManager__fetchDispatches)
    return dict(full_path_ns=elapsed, poll_preemption_ns=preemption_ns,
                first_resume_reference_ns=first_resume_ns, scheduler_ticks=calls,
                submissions=len(executor.submissions), resubmissions=len(executor.submissions)-1,
                original_future_retained_after_poll=retained), response['data']


class VisionSwitchSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_VISION_SWITCH_SPEED') == '1',
                         'Explicit offline ordinary Vision switch A/B benchmark required')
    def test_ad0201d_and_candidate_switch_speed(self):
        sample_count = scheduler_sample_count()
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        root = Path(__file__).resolve().parents[2]
        source_path = root/'src/live/core/exchange/binance_api.py'
        baseline = 'ad0201d'
        head = subprocess.check_output(['git', '-C', str(root), 'show',
                                        baseline+':src/live/core/exchange/binance_api.py'])
        candidate = source_path.read_bytes()
        variants = {}
        for name, source in (('head', head), ('candidate', candidate)):
            module = types.ModuleType('_vision_switch_'+name)
            module.__file__ = str(source_path)
            exec(compile(source, str(source_path)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module.BinanceAPIManager
        payload = archive('aggTrade')
        print('ATM_VISION_SWITCH_SOURCES_JSON '+json.dumps(dict(
            baseline_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', baseline], text=True).strip(),
            head_sha256=hashlib.sha256(head).hexdigest(), candidate_sha256=hashlib.sha256(candidate).hexdigest(),
            payload_sha256=hashlib.sha256(payload).hexdigest(), symbol='ETHUSDT', target='aggTrade', recentRecoveryPending=0,
            scope='Unchanged source; offline running/done download Futures; scheduler, handlers, ZIP parse, dispatch and ACK; fixture/input delivery/validation excluded; GC enabled',
            timing='Sum of real scheduler calls and ACK durations; poll_preemption is equivalent poll work including cancellation; first_resume is unequal-work reference only; full_path delivers the same 60 rows',
            limitations='No network, executor threads, DB, transport or real download latency; one outstanding DM file, no saturated recovery case'),
            sort_keys=True), flush=True)
        reports = []
        for state in ('running', 'done', 'no_preemption'):
            observations = defaultdict(list)
            signature = None
            for iteration in range(sample_count+1):
                batch = defaultdict(list)
                for repeat in range(10):
                    order = ('head', 'candidate') if (iteration+repeat) % 2 == 0 else ('candidate', 'head')
                    for name in order:
                        observed, rows = switch_sample(self, variants[name], payload, state)
                        if signature is None:
                            signature = rows
                        self.assertEqual(rows, signature, name+' output differs for '+state)
                        expected_duplicates = int(name == 'head' and state != 'no_preemption')
                        self.assertEqual(observed['resubmissions'], expected_duplicates)
                        if state != 'no_preemption':
                            self.assertEqual(observed['original_future_retained_after_poll'], name == 'candidate')
                        batch[name].append(observed)
                if iteration:
                    for name, values in batch.items():
                        # One reported timing sample is the mean of ten real,
                        # independently initialized, alternating A/B trials.
                        observed = dict(values[0])
                        for key in ('poll_preemption_ns', 'first_resume_reference_ns', 'full_path_ns'):
                            if observed[key] is not None:
                                observed[key] = statistics.mean(value[key] for value in values)
                        self.assertTrue(all(value['scheduler_ticks'] == observed['scheduler_ticks'] for value in values))
                        observed.update(trials=10, total_submissions=sum(value['submissions'] for value in values),
                                        total_resubmissions=sum(value['resubmissions'] for value in values))
                        observations[name].append(observed)
            timings = {}
            for scope in ('poll_preemption_ns', 'first_resume_reference_ns', 'full_path_ns'):
                if state == 'no_preemption' and scope != 'full_path_ns':
                    continue
                summary = {}
                for name, values in observations.items():
                    raw = [value[scope] for value in values]
                    summary[name] = dict(sample_count=len(raw), mean_ns=statistics.mean(raw),
                                         median_ns=statistics.median(raw), raw_ns=raw)
                timings[scope] = dict(samples=summary,
                    candidate_mean_change_pct=(summary['candidate']['mean_ns']/summary['head']['mean_ns']-1)*100,
                    candidate_median_change_pct=(summary['candidate']['median_ns']/summary['head']['median_ns']-1)*100,
                    equivalent_work=scope != 'first_resume_reference_ns',
                    rollback_required=scope != 'first_resume_reference_ns' and (
                        summary['candidate']['mean_ns']/summary['head']['mean_ns'] >= 1.1 or
                        summary['candidate']['median_ns']/summary['head']['median_ns'] >= 1.1))
            reports.append(dict(state_at_poll=state, warmup_batches_per_variant=1, trials_per_batch=10,
                                measured_trials_per_variant=sample_count*10, identical_output=True,
                                rows_per_trial=60, timings=timings,
                                observations={name: [dict((key, value) for key, value in item.items()
                                                         if not key.endswith('_ns')) for item in values]
                                              for name, values in observations.items()}))
        print('ATM_VISION_SWITCH_SPEED_JSON '+json.dumps(reports, sort_keys=True), flush=True)
        for report in reports:
            for scope, timing in report['timings'].items():
                self.assertFalse(timing['rollback_required'], report['state_at_poll']+'/'+scope+
                                 ': candidate is at least 10% slower by mean or median; rollback required')


class RecoverySchedulerSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RECOVERY_HOL_REGRESSION') in ('before', 'after'),
                         'Explicit offline recentRecovery HOL regression required')
    def test_pinned_recent_recovery_hol(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        variants, sources = recovery_variants()
        print('ATM_RECOVERY_HOL_SOURCES_JSON '+json.dumps(sources, sort_keys=True), flush=True)
        print('ATM_RECOVERY_HOL_REGRESSION_JSON '+json.dumps(recent_recovery_hol_checks(
            self, variants, os.environ['ATM_RECOVERY_HOL_REGRESSION']), sort_keys=True), flush=True)

    @unittest.skipUnless(os.environ.get('ATM_RECOVERY_SCHEDULER_SPEED') == '1',
                         'Explicit offline recovery scheduler A/B benchmark required')
    def test_head_and_candidate_speed(self):
        sample_count = scheduler_sample_count()
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        variants, sources = recovery_variants()
        payloads = {target: archive(target) for target in ('kline', 'metric')}
        print(json.dumps(dict(event='recovery_scheduler_sources',
                              **sources,
                              payload_sha256={key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()},
                              scope='Unchanged scheduler/handlers/ZIP parse/dispatch and ACK; in-memory IPC, no transport, network or DB; fixture creation and validation excluded; GC enabled'), sort_keys=True), flush=True)
        print('ATM_RECOVERY_SCHEDULER_REGRESSION_JSON '+json.dumps(
            regression_checks(self, variants, payloads)+recent_recovery_hol_checks(self, variants),
            sort_keys=True), flush=True)
        reports = []
        for scope in ('waiting_scheduler', 'received_zip_18', 'formatted_19'):
            samples = defaultdict(list)
            signatures = {}
            ticks = defaultdict(list)
            for iteration in range(sample_count+1):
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


METRIC_LANES_BASELINE = os.environ.get('ATM_METRIC_LANES_BASELINE', '1d63096')
if not re.fullmatch(r'[0-9a-fA-F]{7,40}', METRIC_LANES_BASELINE):
    raise ValueError('ATM_METRIC_LANES_BASELINE must be a 7-40 character hexadecimal commit ID')
METRIC_LANES_NOW = 1797228000
METRIC_LANES_RECENT = METRIC_LANES_NOW-600
METRIC_LANES_OLD = METRIC_LANES_RECENT-40*86400


def first_open_variants():
    root = Path(__file__).resolve().parents[2]
    relative = 'src/live/core/exchange/binance_api.py'
    baseline = os.environ.get('ATM_FIRST_OPEN_BASELINE', '7ff4c72298c075bde2511c7ed77957eb82ac9c0a')
    if baseline != 'HEAD' and not re.fullmatch(r'[0-9a-fA-F]{7,40}', baseline):
        raise ValueError('ATM_FIRST_OPEN_BASELINE must be HEAD or a hexadecimal commit ID')
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', baseline], text=True).strip()
    sources = dict(head=subprocess.check_output(['git', '-C', str(root), 'show', commit+':'+relative]),
                   candidate=(root/relative).read_bytes())
    variants = {}
    for name, source in sources.items():
        module = types.ModuleType('_first_open_'+name)
        module.__file__ = str(root/relative)
        exec(compile(source, str(root/relative)+'@'+name, 'exec'), module.__dict__)
        variants[name] = module
    return variants, dict(baseline_commit=commit,
        sha256={name: hashlib.sha256(source).hexdigest() for name, source in sources.items()})


class FirstOpenMetricClient:
    """REST transport edge only; original scheduling, rate guards and formatting run."""
    def __init__(self, symbols, bucket):
        self.symbols, self.bucket, self.calls = set(symbols), bucket, []

    def response(self, endpoint, kwargs):
        expected = dict(symbol=kwargs['symbol'], period='5m', startTime=self.bucket*1000,
                        endTime=(self.bucket+299)*1000, limit=500)
        if kwargs != expected or kwargs['symbol'] not in self.symbols:
            raise AssertionError('Unexpected offline Metric endpoint arguments')
        self.calls.append((kwargs['symbol'], endpoint))
        if endpoint == 'OI':
            return [dict(timestamp=self.bucket*1000, sumOpenInterest='10', sumOpenInterestValue='1000')]
        return [dict(timestamp=self.bucket*1000, longShortRatio='1.2')]

    def futures_open_interest_hist(self, **kwargs):
        return self.response('OI', kwargs)

    def futures_global_longshort_ratio(self, **kwargs):
        return self.response('LS', kwargs)


def recent_metric_fairness_variants(compare=False):
    root = Path(__file__).resolve().parents[2]
    relative = 'src/live/core/exchange/binance_api.py'
    sources = {'candidate': (root/relative).read_bytes()}
    if compare:
        sources['head'] = subprocess.check_output(
            ['git', '-C', str(root), 'show', 'd76edfc:'+relative])
    variants = {}
    for name, source in sources.items():
        module = types.ModuleType('_recent_metric_fairness_'+name)
        module.__file__ = str(root/relative)
        exec(compile(source, str(root/relative)+'@'+name, 'exec'), module.__dict__)
        variants[name] = module
    return variants


def recent_metric_fairness_sample(test, module, bucket, require_progress=False):
    """Real scheduler/REST path; only clock and transport edges are virtual."""
    clock = types.SimpleNamespace(now=1000.)
    virtual_time = types.SimpleNamespace(**module.time.__dict__)
    virtual_time.monotonic = lambda: clock.now
    virtual_time.time = lambda: bucket+600+clock.now-1000
    virtual_time.time_ns = lambda: int(virtual_time.time()*1_000_000_000)
    elapsed, offset = 0, 0
    symbols = ('DASHUSDT', 'BNBUSDT', 'ZECUSDT')
    client = FirstOpenMetricClient(symbols, bucket)
    registered = {}
    pair_times = []
    with patch.object(module, 'time', virtual_time):
        api = initialize(module.BinanceAPIManager)
        api.config_BinanceAPI = dict(rateLimitIPSharingNumber=1, print_Update=False,
                                    print_Warning=False, print_Error=False)
        api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
            'REQUEST_WEIGHT': [dict(limit=2400, interval_sec=60, tracker_usedLimit=0)]}
        api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = set()
        api._BinanceAPIManager__binance_createdOrders = {}
        api._BinanceAPIManager__binance_client_default = client
        api._BinanceAPIManager__binance_fetchTaskHandlers[('REST', 'metric')] = api._BinanceAPIManager__handleFetchTask_REST_metric

        def enqueue(symbol, request_id):
            request = register(api, symbol, 'metric', request_id, recovery=True,
                               priority=1, fetch_ranges=[(bucket, bucket+59)])
            # Discovery has returned; production generation and all subsequent
            # statuses, selection timestamps and throttle deadlines run unchanged.
            request['_status'], request['_GBVFResult'] = 'generateTasks', []
            registered[request_id] = symbol
            return request

        def step():
            nonlocal elapsed, offset
            previous = len(client.calls)
            started = time.perf_counter_ns()
            api._BinanceAPIManager__processFetchRequests()
            offset = acknowledge(api, offset)
            elapsed += time.perf_counter_ns()-started
            new_calls = client.calls[previous:]
            if new_calls:
                test.assertEqual(new_calls, [(new_calls[0][0], 'OI'), (new_calls[0][0], 'LS')])
                pair_times.append(clock.now)
            test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
            test.assertFalse(api._BinanceAPIManager__fetchDispatches)

        # A real completed pair closes the initial one-second DM slot.
        enqueue(symbols[0], 1)
        for _ in range(8):
            step()
        test.assertFalse(api._BinanceAPIManager__binance_fetchRequests)
        test.assertEqual(client.calls, [(symbols[0], 'OI'), (symbols[0], 'LS')])
        clock.now += .25
        for index, symbol in enumerate(symbols):
            enqueue(symbol, 10+index)
        # Derive the legacy favored symbol from the actual set order. This
        # reproduces starvation under every hash seed without replacing sets.
        order = tuple(api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority[1])
        favored, older = order[0], order[-1]
        older_id = next(request_id for request_id, symbol in registered.items()
                        if request_id >= 10 and symbol == older)
        for _ in range(8):
            step()
        test.assertEqual(len(client.calls), 2, 'Closed DM slot must reject every pending REST pair')
        progress_second = None
        for second in range(1, 13):
            clock.now = 1000.+second
            enqueue(favored, 100+second)
            for _ in range(8):
                step()
            if progress_second is None and any(item['requestID'] == older_id and item['complete']
                                               for item in api.ipcA.results):
                progress_second = second
            # Repeated scheduler turns inside the closed slot cannot send more.
            before = len(client.calls)
            clock.now += .5
            for _ in range(4):
                step()
            test.assertEqual(len(client.calls), before, 'DM pairs must remain one second apart')
        if require_progress:
            test.assertIsNotNone(progress_second,
                'An older equally eligible recent request starved while newer favored-symbol requests arrived')
        # Identical fixed drain work for the A/B speed comparison, including
        # empty scheduler turns; validation and registration are not timed.
        for second in range(13, 49):
            clock.now = 1000.+second
            for _ in range(8):
                step()
        test.assertFalse(api._BinanceAPIManager__binance_fetchRequests)
        test.assertEqual(api._BinanceAPIManager__recentRecoveryPending, 0)
        test.assertFalse(api._BinanceAPIManager__binance_visionExecutor.submissions)
        test.assertEqual(len(pair_times), len(registered))
        test.assertTrue(all(right-left >= 1 for left, right in zip(pair_times, pair_times[1:])))
        throttle = api._BinanceAPIManager__metricRESTThrottle
        test.assertEqual(len(throttle['requests']), len(registered)*2)
        test.assertEqual(len(throttle['dmRequests']), len(registered)*2)
        test.assertLessEqual(len(throttle['requests']), throttle['totalLimit'])
        test.assertLessEqual(len(throttle['dmRequests']), throttle['dmLimit'])
        results = defaultdict(list)
        completions = defaultdict(int)
        for item in api.ipcA.results:
            results[item['requestID']].extend(item['functionResult']['data'])
            completions[item['requestID']] += int(item['complete'])
        test.assertEqual(set(results), set(registered))
        for request_id in registered:
            test.assertEqual(completions[request_id], 1)
            test.assertEqual(len(results[request_id]), 1)
            test.assertEqual(results[request_id][0][:5], (bucket, bucket+59, 10., 1000., 1.2))
        signature = sorted((registered[request_id], request_id, rows)
                           for request_id, rows in results.items())
    return elapsed, signature


class RecentMetricFairnessRegression(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RECENT_METRIC_FAIRNESS') == '1',
                         'Explicit offline recent Metric fairness regression required')
    def test_newer_recent_metrics_do_not_starve_older_request_when_pair_slot_reopens(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        module = recent_metric_fairness_variants()['candidate']
        bucket = int(time.time())//300*300-600
        recent_metric_fairness_sample(self, module, bucket, require_progress=True)

    @unittest.skipUnless(os.environ.get('ATM_RECENT_METRIC_FAIRNESS_SPEED') == '1',
                         'Explicit offline contended recent Metric A/B benchmark required')
    def test_contended_recent_metrics_same_work_speed(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        variants = recent_metric_fairness_variants(compare=True)
        bucket = int(time.time())//300*300-600
        samples = defaultdict(list)
        expected = None
        count = scheduler_sample_count()
        for iteration in range(count+1):
            order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
            for name in order:
                elapsed, signature = recent_metric_fairness_sample(self, variants[name], bucket)
                if expected is None:
                    expected = signature
                self.assertEqual(signature, expected, name+' contended recent Metric output differs')
                if iteration:
                    samples[name].append(elapsed)
        summary = {name: dict(mean_ns=statistics.mean(values), median_ns=statistics.median(values))
                   for name, values in samples.items()}
        print('ATM_RECENT_METRIC_FAIRNESS_SPEED_JSON '+json.dumps(dict(
            baseline_commit='d76edfc', paired_samples=count, warmups_per_variant=1,
            samples=summary, identical_outputs=True,
            candidate_mean_change_pct=(summary['candidate']['mean_ns']/summary['head']['mean_ns']-1)*100,
            candidate_median_change_pct=(summary['candidate']['median_ns']/summary['head']['median_ns']-1)*100),
            sort_keys=True), flush=True)


def first_open_metric_fixture(module, bucket, blocked=False):
    api = initialize(module.BinanceAPIManager)
    symbols = ['ZILUSDT']+['OFFLINE%02dUSDT' % index for index in range(50)]
    api.config_BinanceAPI = dict(rateLimitIPSharingNumber=1, print_Update=False,
                                print_Warning=False, print_Error=False)
    api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
        'REQUEST_WEIGHT': [dict(limit=2400, interval_sec=60, tracker_usedLimit=0)]}
    api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = set()
    api._BinanceAPIManager__binance_createdOrders = {}
    client = FirstOpenMetricClient(symbols, bucket)
    api._BinanceAPIManager__binance_client_default = client
    api._BinanceAPIManager__binance_fetchTaskHandlers[('REST', 'metric')] = api._BinanceAPIManager__handleFetchTask_REST_metric
    # The incident had 51 pending polls and one already completed DM discovery.
    # Its unrelated depth discovery stays RUNNING throughout every trial.
    for index, symbol in enumerate(symbols):
        request = register(api, symbol, 'metric', 1000+index, cause='poll',
                           fetch_ranges=[(bucket, bucket+59)])
        request['_status'] = 'generateTasks'
        request['_GBVFResult'] = []
        state = api._BinanceAPIManager__binance_TWM_StreamingData[symbol]
        state['updatedTypes'] = 0
        state['metrics'].update(metrics={}, lastInterval=None, lastStream=None,
                                pollingStandBy=None, pollingRetry=None)
    dm = register(api, 'ZILUSDT', 'metric', 7, recovery=True,
                  fetch_ranges=[(bucket, bucket+59)])
    completed = Future()
    completed.set_result([])
    dm['_status'], dm['_GBVFFuture'] = 'GBVF_waiting', completed
    api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('ZILUSDT', 'metric', 'dm')
    api._BinanceAPIManager__currentFetchRequest = dm
    discovery = Future()
    discovery.set_running_or_notify_cancel()
    request = dict(_status='GBVF_waiting', _GBVFFuture=discovery, _waitUntil=0,
                   requester='DATAMANAGER', requestID=8)
    api._BinanceAPIManager__binance_firstOpenTSSearchRequests = {'ZILUSDT': {'depth': request}}
    api._BinanceAPIManager__binance_firstOpenTSSearchQueue = {'ZILUSDT': {'depth'}} if blocked else {}
    return api, client, discovery


def first_open_metric_sample(test, module, bucket, blocked=False):
    api, client, discovery = first_open_metric_fixture(module, bucket, blocked)
    elapsed, calls, offset, first_progress = 0, 0, 0, None
    first_turn = None
    while calls < 128 and api._BinanceAPIManager__binance_fetchRequests:
        started = time.perf_counter_ns()
        api._BinanceAPIManager__processFetchRequests()
        offset = acknowledge(api, offset)
        duration = time.perf_counter_ns()-started
        elapsed += duration
        calls += 1
        if first_turn is None:
            first_turn = duration
        if client.calls and first_progress is None:
            first_progress = calls
    streams = api._BinanceAPIManager__binance_TWM_StreamingData
    poll_rows = sorted((symbol, tuple(sorted(state['metrics']['metrics'].items())))
                       for symbol, state in streams.items() if state['metrics']['metrics'])
    dm_rows = [row for item in api.ipcA.results for row in item['functionResult']['data']]
    test.assertTrue(discovery.running())
    test.assertFalse(discovery.cancelled())
    test.assertFalse(api._BinanceAPIManager__binance_visionExecutor.submissions)
    if first_progress is not None:
        test.assertEqual(len(poll_rows), 51)
        test.assertTrue(all(len(rows) == 1 and rows[0][1][2:5] == (10., 1000., 1.2)
                            for _, rows in poll_rows))
        test.assertEqual(len(dm_rows), 1)
        test.assertEqual(dm_rows[0][0:5], (bucket, bucket+59, 10., 1000., 1.2))
        test.assertEqual(len(client.calls), 104)
        test.assertEqual(sum(endpoint == 'OI' for _, endpoint in client.calls), 52)
        test.assertFalse(api._BinanceAPIManager__binance_fetchRequests)
        test.assertEqual(len(api._BinanceAPIManager__metricRESTThrottle['requests']), 104)
        test.assertEqual(len(api._BinanceAPIManager__metricRESTThrottle['dmRequests']), 2)
        test.assertFalse(api._BinanceAPIManager__fetchDispatches)
        test.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
        test.assertEqual(api._BinanceAPIManager__recentRecoveryPending, 0)
    return dict(first_turn_ns=first_turn, full_path_ns=elapsed, scheduler_ticks=calls,
                first_progress_tick=first_progress, endpoint_calls=len(client.calls),
                poll_symbols=len(poll_rows), dm_rows=len(dm_rows),
                stalled=bool(api._BinanceAPIManager__binance_fetchRequests)), (poll_rows, dm_rows)


class FirstOpenMetricRegression(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_REGRESSION') == 'after',
                         'Explicit offline first-open timeout/retry regression required')
    def test_first_open_timeout_retries_next_minute_and_empty_listing_next_hour(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        variants, _ = first_open_variants()
        module = variants['candidate']
        fixed = int(time.time())//3600*3600+120
        clock = types.SimpleNamespace(time_ns=lambda: fixed*1_000_000_000)
        original_time = module.time
        clock.__dict__.update({name: getattr(original_time, name)
                               for name in ('time', 'monotonic', 'perf_counter', 'perf_counter_ns')})

        class Session:
            def __init__(self, responses):
                self.responses, self.calls = iter(responses), []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs.get('timeout') != 10:
                    raise AssertionError('S3 listing must have the production ten-second timeout')
                response = next(self.responses)
                if isinstance(response, Exception):
                    raise response
                return response

        empty = types.SimpleNamespace(status_code=200,
            text='<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated></ListBucketResult>')
        for response, first_only, expected, wait in (
                (TimeoutError('offline S3 timeout'), True, None, fixed+60),
                (types.SimpleNamespace(status_code=429), True, None, fixed+60),
                (empty, True, [], fixed//3600*3600+3600),
                (TimeoutError('offline general listing timeout'), False, [], None)):
            api = initialize(module.BinanceAPIManager)
            api.config_BinanceAPI = dict(print_Error=False, print_Warning=False)
            session = Session([response])
            api._BinanceAPIManager__binance_visionSession = session
            result = api._BinanceAPIManager__getBinanceVisionFiles(
                'ZILUSDT', 'depth', fixed, fixed+59, firstOnly=first_only)
            self.assertEqual(result, expected)
            self.assertEqual(len(session.calls), 1, 'No immediate retry after failed HTTP listing')
            if not first_only:
                continue
            future = Future()
            future.set_result(result)
            request = dict(_status='GBVF_waiting', _GBVFFuture=future,
                           _waitUntil=0, requester='DATAMANAGER', requestID=8)
            api._BinanceAPIManager__binance_firstOpenTSSearchRequests = {'ZILUSDT': {'depth': request}}
            api._BinanceAPIManager__binance_firstOpenTSSearchQueue = {'ZILUSDT': {'depth'}}
            api._BinanceAPIManager__binance_firstOpenTSSearchQueue_lastUpdated_ns = 0
            api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols = {'ZILUSDT': {'status': 'TRADING'}}
            executor = OfflineExecutor(allow_discovery=True)
            api._BinanceAPIManager__binance_visionExecutor = executor
            # Only this correctness test advances the external wall-clock edge;
            # the production deadline/update/submit logic is left intact.
            with patch.object(module, 'time', clock):
                api._BinanceAPIManager__processFirstOpenTSSearchRequests()
                self.assertEqual(request['_status'], 'pending')
                self.assertIsNone(request['_GBVFFuture'])
                self.assertEqual(request['_waitUntil'], wait)
                self.assertFalse(api._BinanceAPIManager__binance_firstOpenTSSearchQueue)
                clock.time_ns = lambda: (wait-1)*1_000_000_000
                api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
                self.assertFalse(api._BinanceAPIManager__binance_firstOpenTSSearchQueue)
                clock.time_ns = lambda: (wait+10)*1_000_000_000
                api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
                self.assertEqual(api._BinanceAPIManager__binance_firstOpenTSSearchQueue, {'ZILUSDT': {'depth'}})
                api._BinanceAPIManager__processFirstOpenTSSearchRequests()
                self.assertEqual(request['_status'], 'GBVF_waiting')
                self.assertEqual(len(executor.submissions), 1)
                self.assertTrue(executor.submissions[0][0]['firstOnly'])
            clock.time_ns = lambda: fixed*1_000_000_000
            self.assertFalse(api.ipcA.results, 'Failed/empty listing must not announce a false first-open timestamp')
        print('ATM_FIRST_OPEN_TIMEOUT_JSON '+json.dumps(dict(timeout_seconds=10,
            timeout_retry_seconds=60, http_429_retry_seconds=60, empty_retry='next UTC hour',
            retry_submission_verified=True, general_failure_returns_empty=True,
            limitations='In-memory HTTP failures and wall-clock edge; no actual ten-second sleep/network or live server'), sort_keys=True), flush=True)

    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_REGRESSION') in ('before', 'after'),
                         'Explicit offline first-open Metric regression required')
    def test_first_open_does_not_starve_51_metric_polls_and_dm(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        variants, sources = first_open_variants()
        bucket = int(time.time())//300*300-300
        mode = os.environ['ATM_FIRST_OPEN_REGRESSION']
        reports = {}
        for name, module in variants.items():
            observed, _ = first_open_metric_sample(self, module, bucket, blocked=True)
            reports[name] = observed
            stalled = name == 'head' or mode == 'before'
            self.assertEqual(observed['stalled'], stalled)
            self.assertEqual(observed['endpoint_calls'], 0 if stalled else 104)
        print('ATM_FIRST_OPEN_REGRESSION_JSON '+json.dumps(dict(**sources, mode=mode,
            variants=reports, limitations='Offline snapshot; 51 poll requests and one finished DM discovery; persistent depth discovery; no live DB persistence claim; stalled path excluded from speed ratios'), sort_keys=True), flush=True)

    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_SPEED') == '1',
                         'Explicit offline first-open scheduler A/B speed comparison required')
    def test_same_work_main_and_full_metric_path_speed(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        count = scheduler_sample_count()
        variants, sources = first_open_variants()
        bucket = int(time.time())//300*300-300
        samples = defaultdict(list)
        expected = None
        for iteration in range(count+1):
            order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
            for name in order:
                observed, signature = first_open_metric_sample(self, variants[name], bucket)
                self.assertFalse(observed['stalled'], 'Unequal/incomplete work cannot be used for a speed ratio')
                if expected is None:
                    expected = signature
                self.assertEqual(signature, expected, 'Same input must produce identical Metric output')
                if iteration:
                    samples[name].append(observed)
        reports = []
        for scope in ('first_turn_ns', 'full_path_ns'):
            summary = {}
            for name, trials in samples.items():
                raw = [trial[scope] for trial in trials]
                summary[name] = dict(mean_ns=statistics.mean(raw), median_ns=statistics.median(raw), raw_ns=raw)
            reports.append(dict(scope=scope, samples=summary,
                candidate_mean_change_pct=(summary['candidate']['mean_ns']/summary['head']['mean_ns']-1)*100,
                candidate_median_change_pct=(summary['candidate']['median_ns']/summary['head']['median_ns']-1)*100))
        print('ATM_FIRST_OPEN_SPEED_JSON '+json.dumps(dict(**sources, paired_samples=count,
            warmups_per_variant=1, gc_enabled=gc.isenabled(), reports=reports,
            scope='Same 51 poll + one finished DM discovery without first-open queue; unchanged full source, real rate guards/REST formatter/poll stream/DM dispatch/ACK; only REST client and IPC are memory edges; real CPU nanoseconds; no clock replacement',
            limitations='Fixture and validation excluded; sum of scheduler plus ACK time; no network/executor/DB latency; blocked baseline cannot be compared as equivalent speed'), sort_keys=True), flush=True)


class MetricLanesGCDiagnostics:
    """Observe the default collector, without collection, filtering or threshold changes."""
    def __init__(self):
        self.context = ('setup', 'both', -1)
        self.phase = 'setup'
        self.events = []
        self.pending = {}
        self.enabled = gc.isenabled()
        self.thresholds = gc.get_threshold()

    def begin(self, scope, variant, iteration):
        self.context = (scope, variant, iteration)
        self.phase = 'fixture_preparation'

    def callback(self, phase, info):
        stamp = time.perf_counter_ns()
        generation = info['generation']
        if phase == 'start':
            self.pending[generation] = (stamp, self.context, self.phase)
        elif phase == 'stop':
            started = self.pending.pop(generation, None)
            if started is not None:
                begin, (scope, variant, iteration), stage = started
                self.events.append(dict(scope=scope, variant=variant, iteration=iteration,
                    warmup=iteration == 0, phase=stage, generation=generation,
                    elapsed_ns=stamp-begin, collected=info['collected'],
                    uncollectable=info['uncollectable']))

    def report(self):
        grouped = defaultdict(list)
        for event in self.events:
            grouped[(event['scope'], event['variant'], event['phase'], event['generation'])].append(event['elapsed_ns'])
        summary = [dict(scope=scope, variant=variant, phase=phase, generation=generation,
                        count=len(values), total_ns=sum(values), mean_ns=statistics.mean(values),
                        median_ns=statistics.median(values), max_ns=max(values))
                   for (scope, variant, phase, generation), values in sorted(grouped.items())]
        return dict(enabled_at_start=self.enabled, enabled_at_end=gc.isenabled(),
            thresholds_at_start=self.thresholds, thresholds_at_end=gc.get_threshold(),
            collector_settings_changed=False, raw_samples_filtered=False,
            missing_summary_groups_have_zero_collections=True,
            timing='Real perf_counter_ns between this callback start/stop; includes collector and callback overhead; measured pauses remain in raw benchmark timings',
            generation_summary=summary, events=self.events)


def metric_lanes_variants():
    """Execute both complete, unmodified Worker sources; replace only their clock edge."""
    root = Path(__file__).resolve().parents[2]
    source_path = root/'src/live/core/market_data/market.py'
    baseline = subprocess.check_output(['git', '-C', str(root), 'show',
                                       METRIC_LANES_BASELINE+':src/live/core/market_data/market.py'])
    candidate = source_path.read_bytes()
    variants = {}
    for name, source in (('head', baseline), ('candidate', candidate)):
        module = types.ModuleType('_metric_lanes_'+name)
        module.__file__ = str(source_path)
        exec(compile(source, str(source_path)+'@'+name, 'exec'), module.__dict__)
        # Preserve every other time API, including the real performance clock.
        # Assigning a module-local clock does not patch Python's shared time module.
        clock = types.SimpleNamespace(now=METRIC_LANES_NOW)
        module.time = types.SimpleNamespace(**vars(time))
        module.time.time = lambda clock=clock: clock.now
        variants[name] = (module, clock)
    return variants, dict(
        baseline_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse',
                                                METRIC_LANES_BASELINE], text=True).strip(),
        head_sha256=hashlib.sha256(baseline).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate).hexdigest())


class MetricLanesIPC:
    """Record the IPC edge without starting a transport, process or thread."""
    def __init__(self):
        self.fetches = []
        self.messages = []
        self.statuses = []
        self.logs = []

    def sendFAR(self, **params):
        if params['functionID'] == 'fetchData':
            if params['targetProcess'] != 'BINANCEAPI':
                raise AssertionError('Unexpected fetch destination')
            request_id = len(self.fetches)+1
            self.fetches.append((request_id, params))
            return request_id
        if (params['targetProcess'], params['functionID']) not in (
                ('GUI', 'onFetchStatusUpdate'), ('BINANCEAPI', 'acknowledgeMarketDataFetch')):
            raise AssertionError('Unexpected IPC edge: '+repr(params))
        self.messages.append({key: value for key, value in params.items() if key != 'farrHandler'})
        return None

    def sendPRDEDIT(self, **params):
        if (params['targetProcess'], params['prdAddress']) != ('GUI', 'FETCHSTATUS'):
            raise AssertionError('Unexpected property update')
        self.statuses.append(params)

    def release_handlers(self):
        # The test recorder owns these references after delivery. Keeping bound
        # handlers creates Worker -> IPC -> fetch record -> Worker cycles across
        # trials. Release only recorder-owned references, outside measured work.
        for _, params in self.fetches:
            params.pop('farrHandler', None)


def metric_lanes_fixture(module, symbols=50):
    """Same in-memory Worker state shape as MetricRecentRecoveryTests.fixture."""
    worker = module.Worker.__new__(module.Worker)
    targets = ('kline', 'depth', 'aggTrade', 'metric')
    requests = dict(active={target: {} for target in targets},
                    pending={target: set() for target in targets},
                    validBufferLength=0, pauseRequested=False)
    worker._Worker__fetchRequests = requests
    worker._Worker__initializeFetchDispatchState()
    worker._Worker__fetchStatus = dict(lastFetched=None,
        **{'fetchSpeed_'+target: None for target in targets})
    worker._Worker__marketData = {}
    for index in range(symbols):
        state = dict(collecting=(True, True), metric_firstOpenTS=None,
                     metrics_availableRanges=None,
                     metrics_dummyRanges=[[METRIC_LANES_OLD, METRIC_LANES_OLD+59],
                                          [METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]],
                     _stream_metrics=dict(metrics=[], ranges=[], firstOpenTS=None, lastOpenTS=None))
        for kind in ('fill', 'refetch', 'import'):
            state['_fetch_metrics_'+kind] = dict(data=[], availableRanges=None, dummyRanges=None)
        worker._Worker__marketData[f'METRIC{index:02d}'] = state
    worker._Worker__ipcA = MetricLanesIPC()
    logs = worker._Worker__ipcA.logs
    worker._Worker__logger = lambda **params: logs.append(params)
    return worker, requests, worker._Worker__ipcA


def metric_lanes_register(worker, immediate):
    for symbol, state in worker._Worker__marketData.items():
        worker._Worker__scheduleMarketRecovery(symbol, 'metric', state['metrics_dummyRanges'], immediate=immediate)


def metric_lanes_dispatch_all(worker, ipc, count=50):
    ticks = 0
    while len(ipc.fetches) < count and ticks < count:
        worker._Worker__dispatchMarketRecoveries()
        ticks += 1
    return ticks


def metric_lanes_sample(test, module, clock, scope, diagnostics):
    diagnostics.phase = 'fixture_preparation'
    clock.now = METRIC_LANES_NOW
    worker, requests, ipc = metric_lanes_fixture(module)
    # Identical complete response payloads are prepared outside measured work.
    responses = [dict(target='metric', fetchedRange=[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59],
                      status='complete', dispatchID=index+1,
                      data=[(METRIC_LANES_RECENT, METRIC_LANES_RECENT+59,
                             10., 1000., 1.2, True, module.FORMATTEDDATATYPE_FETCHED)])
                 for index in range(50)]
    if scope != 'registration_to_response_completion':
        metric_lanes_register(worker, immediate=scope != 'not_due_2000_ticks')
    diagnostics.phase = 'measured'
    started = time.perf_counter_ns()
    if scope == 'not_due_2000_ticks':
        for _ in range(2000):
            worker._Worker__dispatchMarketRecoveries()
        ticks = 2000
    else:
        if scope == 'registration_to_response_completion':
            metric_lanes_register(worker, immediate=True)
        ticks = metric_lanes_dispatch_all(worker, ipc)
        if scope == 'registration_to_response_completion':
            for (request_id, params), response in zip(ipc.fetches, responses):
                params['farrHandler']('BINANCEAPI', request_id, response)
            while not worker._Worker__taskQueue_fetch.empty():
                worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
    elapsed = time.perf_counter_ns()-started
    diagnostics.phase = 'validation_and_release'
    ipc.release_handlers()
    symbols = sorted(worker._Worker__marketData)
    if scope == 'not_due_2000_ticks':
        test.assertFalse(ipc.fetches)
        test.assertFalse(ipc.messages)
        test.assertEqual(len(requests['recovery']), 50)
        test.assertFalse(requests['active']['metric'])
    else:
        test.assertEqual(sorted(params['functionParams']['symbol'] for _, params in ipc.fetches), symbols)
        for _, params in ipc.fetches:
            test.assertEqual(params['functionParams'], dict(symbol=params['functionParams']['symbol'],
                target='metric', fetchTargetRanges=[[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]], recentRecovery=True))
        if scope == 'registration_to_response_completion':
            test.assertFalse(requests['active']['metric'])
            test.assertEqual((requests['queuedRows'], requests['bufferedRows'], requests['validBufferLength']), (0, 50, 50))
            test.assertEqual(sum(message['functionID'] == 'acknowledgeMarketDataFetch' for message in ipc.messages), 50)
        else:
            test.assertEqual(len(requests['active']['metric']), 50)
    signature = dict(inputs=[(symbol, state['metrics_dummyRanges']) for symbol, state in sorted(worker._Worker__marketData.items())],
        requests=[(request_id, params['functionParams']) for request_id, params in ipc.fetches],
        messages=ipc.messages, statuses=ipc.statuses,
        buffered=[(symbol, state['_fetch_metrics_refetch']['data'])
                  for symbol, state in sorted(worker._Worker__marketData.items())],
        active_count=len(requests['active']['metric']), queued_rows=requests['queuedRows'],
        valid_rows=requests['validBufferLength'])
    return elapsed, ticks, signature


def metric_lanes_wait_trace(test, module, clock):
    """Follow actual heap wakeups and actual empty-response handling; never edit deadlines."""
    clock.now = METRIC_LANES_NOW
    worker, requests, ipc = metric_lanes_fixture(module, symbols=1)
    metric_lanes_register(worker, immediate=True)
    times = dict(recent=[], historical=[])
    trace = []
    offset = 0
    for tick in range(256):
        heap = requests['recoveryQueue']
        test.assertTrue(heap, 'Persistent unresolved input lost its recovery wakeup')
        clock.now = max(clock.now, heap[0][0])
        worker._Worker__dispatchMarketRecoveries()
        for request_id, params in ipc.fetches[offset:]:
            selected = params['functionParams']['fetchTargetRanges']
            mode = 'recent' if params['functionParams'].get('recentRecovery') else 'historical'
            test.assertEqual(selected, [[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]] if mode == 'recent'
                             else [[METRIC_LANES_OLD, METRIC_LANES_OLD+59]])
            times[mode].append(clock.now)
            trace.append(dict(at_seconds=clock.now-METRIC_LANES_NOW, mode=mode, ranges=selected))
            params['farrHandler']('BINANCEAPI', request_id,
                                 dict(target='metric', fetchedRange=None, status='complete', data=[]))
        offset = len(ipc.fetches)
        while not worker._Worker__taskQueue_fetch.empty():
            worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
        test.assertFalse(requests['active']['metric'])
        if all(len(values) >= 7 for values in times.values()):
            break
    test.assertTrue(all(len(values) >= 7 for values in times.values()), 'Retry trace did not cover both caps')
    test.assertEqual(worker._Worker__marketData['METRIC00']['metrics_dummyRanges'],
                     [[METRIC_LANES_OLD, METRIC_LANES_OLD+59],
                      [METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]])
    test.assertFalse(worker._Worker__marketData['METRIC00']['_fetch_metrics_refetch']['data'])
    intervals = {mode: [right-left for left, right in zip(values, values[1:])]
                 for mode, values in times.items()}
    ipc.release_handlers()
    return dict(trace=trace, intervals_seconds=intervals,
                mean_intervals_seconds={mode: statistics.mean(values) for mode, values in intervals.items()},
                median_intervals_seconds={mode: statistics.median(values) for mode, values in intervals.items()},
                interval_sample_count={mode: len(values) for mode, values in intervals.items()},
                empty_responses=len(trace), unresolved_ranges_unchanged=True,
                boundary='Virtual response/clock only; real registration, heap deadlines, IPC callback, queue and completion handler')


def metric_lanes_steady_sample(test, module, clock, worker, requests, ipc, diagnostics):
    """Reuse each actual recovery, with empty complete responses preserving its gap."""
    diagnostics.phase = 'fixture_preparation'
    # Recorder storage is test-owned. No production active/buffer/cache/deadline
    # is cleared or rewritten; the real completion handler empties active work.
    ipc.fetches.clear()
    ipc.messages.clear()
    ipc.statuses.clear()
    ipc.logs.clear()
    if requests.get('recoveryQueue'):
        clock.now = max(clock.now, requests['recoveryQueue'][0][0])
    response = dict(target='metric', fetchedRange=None, status='complete', data=[])
    diagnostics.phase = 'measured'
    started = time.perf_counter_ns()
    metric_lanes_register(worker, immediate=True)
    ticks = metric_lanes_dispatch_all(worker, ipc)
    for request_id, params in ipc.fetches:
        params['farrHandler']('BINANCEAPI', request_id, response)
    while not worker._Worker__taskQueue_fetch.empty():
        worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
    elapsed = time.perf_counter_ns()-started
    diagnostics.phase = 'validation_and_release'
    ipc.release_handlers()
    test.assertEqual(len(ipc.fetches), 50)
    test.assertFalse(requests['active']['metric'])
    test.assertEqual((requests['queuedRows'], requests['bufferedRows'], requests['validBufferLength']), (0, 0, 0))
    test.assertEqual(len(requests['recovery']), 50)
    signature = []
    for request_id, params in ipc.fetches:
        selected = params['functionParams']
        symbol = selected['symbol']
        test.assertEqual(selected, dict(symbol=symbol, target='metric', recentRecovery=True,
            fetchTargetRanges=[[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]]))
        state = worker._Worker__marketData[symbol]
        test.assertEqual(state['metrics_dummyRanges'], [[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]])
        test.assertEqual(requests['recovery'][(symbol, 'metric')]['ranges'], state['metrics_dummyRanges'])
        test.assertFalse(state['_fetch_metrics_refetch']['data'])
        signature.append((request_id, selected, state['metrics_dummyRanges']))
    return elapsed, ticks, signature


class MetricLanesSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_METRIC_LANES_SPEED') == '1',
                         'Explicit offline Metric retry-lane A/B benchmark required')
    def test_metric_lanes_speed_and_actual_retry_wait(self):
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Network probes must be disabled')
        count = int(os.environ.get('ATM_METRIC_LANES_SAMPLES', '40'))
        self.assertTrue(40 <= count <= 200, 'ATM_METRIC_LANES_SAMPLES must be 40-200')
        diagnostics = MetricLanesGCDiagnostics()
        callback = diagnostics.callback
        gc.callbacks.append(callback)
        try:
            self._run_metric_lanes_benchmark(count, diagnostics)
        finally:
            gc.callbacks.remove(callback)
            print('ATM_METRIC_LANES_GC_JSON '+json.dumps(diagnostics.report(), sort_keys=True), flush=True)

    def _run_metric_lanes_benchmark(self, count, diagnostics):
        variants, sources = metric_lanes_variants()
        print('ATM_METRIC_LANES_SOURCES_JSON '+json.dumps(dict(**sources,
            symbols=50, paired_samples=count, alternating_order=True, gc_enabled=gc.isenabled(),
            gc_diagnostics='Default gc.callbacks observed by scope, variant, iteration, phase and generation; removed in finally',
            fixture_cleanup='Recorded bound handlers released after each timed trial; GC behavior and raw samples unchanged',
            scope='Complete unchanged market.py; module-local wall clock and recording IPC edges; no DB/network/threads/program connection',
            limitations='Full path ends after real response completion and in-memory buffer acceptance; DB commit and network/exchange latency excluded; fixture, payload setup and validation excluded'),
            sort_keys=True), flush=True)
        reports = []
        for scope in ('due_50_symbols_schedule_and_send', 'registration_to_response_completion', 'not_due_2000_ticks'):
            samples, ticks = defaultdict(list), defaultdict(list)
            expected = None
            for iteration in range(count+1):
                order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
                for name in order:
                    diagnostics.begin(scope, name, iteration)
                    module, clock = variants[name]
                    elapsed, calls, signature = metric_lanes_sample(self, module, clock, scope, diagnostics)
                    diagnostics.phase = 'comparison_and_summary'
                    if expected is None:
                        expected = signature
                    self.assertEqual(signature, expected, name+' input/output differs for '+scope)
                    if iteration:
                        samples[name].append(elapsed)
                        ticks[name].append(calls)
            summary = {name: dict(sample_count=len(values), mean_ns=statistics.mean(values),
                median_ns=statistics.median(values), raw_ns=values, scheduler_ticks=ticks[name])
                       for name, values in samples.items()}
            mean_ratio = summary['candidate']['mean_ns']/summary['head']['mean_ns']
            median_ratio = summary['candidate']['median_ns']/summary['head']['median_ns']
            reports.append(dict(scope=scope, warmups_per_variant=1, paired_samples=count, samples=summary,
                candidate_mean_change_pct=(mean_ratio-1)*100, candidate_median_change_pct=(median_ratio-1)*100,
                identical_inputs_and_outputs=True, threshold_pct=10,
                rollback_required=mean_ratio >= 1.1 or median_ratio >= 1.1))
        reports.append(self._metric_lanes_steady_benchmark(count, variants, diagnostics))
        diagnostics.context = ('reporting', 'both', -1)
        diagnostics.phase = 'comparison_and_summary'
        print('ATM_METRIC_LANES_SPEED_JSON '+json.dumps(reports, sort_keys=True), flush=True)
        waits = {}
        for name, (module, clock) in variants.items():
            diagnostics.begin('retry_wait_trace', name, -1)
            diagnostics.phase = 'unmeasured_wait_trace'
            waits[name] = metric_lanes_wait_trace(self, module, clock)
        wait_comparison = {}
        for mode in ('recent', 'historical'):
            first_six = {name: values['intervals_seconds'][mode][:6] for name, values in waits.items()}
            summary = {name: dict(sample_count=len(values), mean_seconds=statistics.mean(values),
                                  median_seconds=statistics.median(values), raw_seconds=values)
                       for name, values in first_six.items()}
            wait_comparison[mode] = dict(first_six_successive_retry_intervals=summary,
                candidate_mean_change_pct=(summary['candidate']['mean_seconds']/summary['head']['mean_seconds']-1)*100,
                candidate_median_change_pct=(summary['candidate']['median_seconds']/summary['head']['median_seconds']-1)*100)
        print('ATM_METRIC_LANES_WAIT_JSON '+json.dumps(dict(variants=waits, comparison=wait_comparison),
                                                      sort_keys=True), flush=True)
        self.assertEqual(waits['candidate']['intervals_seconds']['recent'][:6], [60, 120, 240, 480, 600, 600])
        self.assertEqual(waits['candidate']['intervals_seconds']['historical'][:6], [120, 240, 480, 960, 1800, 1800])
        for report in reports:
            self.assertFalse(report['rollback_required'], report['scope']+
                ': candidate is at least 10% slower by mean or median; rollback required')

    def _metric_lanes_steady_benchmark(self, count, variants, diagnostics):
        scope = 'steady_recent_50_symbols_registration_to_empty_completion'
        fixtures = {}
        for name, (module, clock) in variants.items():
            diagnostics.begin(scope, name, -1)
            clock.now = METRIC_LANES_NOW
            worker, requests, ipc = metric_lanes_fixture(module)
            for state in worker._Worker__marketData.values():
                state['metrics_dummyRanges'] = [[METRIC_LANES_RECENT, METRIC_LANES_RECENT+59]]
            fixtures[name] = (worker, requests, ipc)
        samples, ticks, wall_times = defaultdict(list), defaultdict(list), defaultdict(list)
        references = {}
        recent_lane_references = {}
        expected = None
        for iteration in range(count+1):
            order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
            for name in order:
                diagnostics.begin(scope, name, iteration)
                module, clock = variants[name]
                worker, requests, ipc = fixtures[name]
                elapsed, calls, signature = metric_lanes_steady_sample(
                    self, module, clock, worker, requests, ipc, diagnostics)
                diagnostics.phase = 'comparison_and_summary'
                if expected is None:
                    expected = signature
                self.assertEqual(signature, expected, name+' steady input/output differs')
                if name not in references:
                    references[name] = dict(requests['recovery'])
                for key, recovery in requests['recovery'].items():
                    self.assertIs(recovery, references[name][key], 'Steady recovery object was replaced')
                    self.assertEqual(recovery['attempts'], min(iteration+1, 6), 'Retry state did not persist')
                    if name == 'candidate':
                        self.assertEqual(set(recovery['lanes']), {'recent'})
                        self.assertEqual(recovery['lanes']['recent']['attempts'], min(iteration+1, 6))
                        self.assertIs(recovery['lanes']['recent'],
                            recent_lane_references.setdefault(key, recovery['lanes']['recent']),
                            'Steady recent lane object was replaced')
                        self.assertIn('laneCutoff', recovery)
                if iteration:
                    samples[name].append(elapsed)
                    ticks[name].append(calls)
                    wall_times[name].append(clock.now-METRIC_LANES_NOW)
        summary = {name: dict(sample_count=len(values), mean_ns=statistics.mean(values),
            median_ns=statistics.median(values), raw_ns=values, scheduler_ticks=ticks[name],
            real_heap_wakeup_seconds=wall_times[name]) for name, values in samples.items()}
        mean_ratio = summary['candidate']['mean_ns']/summary['head']['mean_ns']
        median_ratio = summary['candidate']['median_ns']/summary['head']['median_ns']
        return dict(scope=scope, warmups_per_variant=1, paired_samples=count, samples=summary,
            persistent_workers_per_variant=1, persistent_recoveries_per_variant=50,
            identical_inputs_and_outputs=True, persistent_retry_state_verified=True,
            unchanged_dummy_ranges_verified=True, empty_complete_responses_per_trial=50,
            timing='Register same unresolved ranges, real due scheduler/send, real FARR callback/queue/completion; fixture cleanup/clock advance/validation excluded',
            cache='Recovery/lane/cache state retained; actual heap time may change cutoff and production code alone decides invalidation',
            candidate_mean_change_pct=(mean_ratio-1)*100, candidate_median_change_pct=(median_ratio-1)*100,
            threshold_pct=10, rollback_required=mean_ratio >= 1.1 or median_ratio >= 1.1)
