"""Opt-in offline HEAD/working-tree scheduler comparison.

ATM_RECOVERY_SCHEDULER_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_VISION_SWITCH_SPEED=1 python tests/run_tests.py test_live_recovery_scheduler_speed
ATM_RECOVERY_HOL_REGRESSION=after python tests/run_tests.py test_live_recovery_scheduler_speed
Use ATM_RECOVERY_HOL_REGRESSION=before before applying the production correction.
ATM_SCHEDULER_SAMPLES selects measured samples for either mode (default 10; 10-60).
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
