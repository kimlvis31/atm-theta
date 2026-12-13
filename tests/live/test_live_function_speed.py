"""Explicit BTCUSDT synthetic benchmarks, before changing the 35 functions.

Use tests/run_tests.py test_live_function_speed with ATM_DIAG_FUNCTION_SPEED=1.
ATM_EDGE_GROUP=dispatch|exchange|storage optionally selects a single group.
Storage requires the previously verified local ATM_WRITER_* test database.
Only function calls are timed. Fixture creation, validation, cleanup and the
initial trace verifying the original function are excluded from each sample.
"""

from collections import Counter
from contextlib import redirect_stdout
import importlib
import inspect
import io
import json
import os
import statistics
import sys
import time
import unittest


TARGETS = {
    'storage': {
        'Worker': ('__init__', '__processLoop', 'terminate', '__pp_saveStreamedData',
                   '__pp_saveFetchedData', '__th_initialDBRead', '__th_setMarketDataCollection',
                   '__th_resetMarketData', '__th_refetchDummyMarketData')},
    'dispatch': {
        'Worker': ('__far_onKlineStreamReceival', '__far_onDepthStreamReceival',
                   '__far_onAggTradeStreamReceival', '__far_onMetricStreamReceival',
                   '__farr_getDataFetchRequestResult', '__th_saveDataFetchResult',
                   '__th_onDataStreamReceival', '__pp_sendFetchRequests'),
        'BinanceAPIManager': ('__init__', '__processSymbolFetchRequests',
                              '__far_pauseMarketDataFetch', '__far_continueMarketDataFetch',
                              '__generateFetchTasks', '__initializeStreamingDataForSymbol')},
    'exchange': {
        'BinanceAPIManager': ('__handleFetchTask_VISION_kline', '__handleFetchTask_VISION_depth',
                              '__handleFetchTask_VISION_aggTrade', '__handleFetchTask_VISION_metric',
                              '__handleFetchTask_REST_kline', '__handleFetchTask_REST_depth',
                              '__handleFetchTask_REST_aggTrade', '__handleFetchTask_REST_metric',
                              '__processInternalStreamMessages_Metric', '__generateInternalStreamMessages',
                              '__processTWMStreamMessages_DepthUpdate', '__processTWMStreamMessages_AggTrade')}}


class LiveFunctionSpeed(unittest.TestCase):
    def test_synthetic_edges(self):
        if os.environ.get('ATM_DIAG_FUNCTION_SPEED') != '1':
            self.skipTest('Requires explicit ATM_DIAG_FUNCTION_SPEED=1')
        if not __debug__:
            self.fail('Run with assertions enabled')
        from live.core.market_data.market import Worker
        from live.core.exchange.binance_api import BinanceAPIManager

        selection = os.environ.get('ATM_EDGE_GROUP')
        self.assertIn(selection, (None, *TARGETS))
        caseFilter = os.environ.get('ATM_EDGE_CASE')
        if caseFilter:
            self.assertIn(selection, TARGETS, 'Select an edge group for a single-case diagnostic')
        classes = {cls.__name__: cls for cls in (Worker, BinanceAPIManager)}
        counts, cases = Counter(), set()
        functions = {}
        for group, spec in TARGETS.items():
            if selection and group != selection:
                continue
            for owner, names in spec.items():
                for name in names:
                    attr = '_'+owner+name if name.startswith('__') and not name.endswith('__') else name
                    key = owner+'.'+name
                    self.assertNotIn(key, functions)
                    functions[key] = getattr(classes[owner], attr)
        if not selection:
            self.assertEqual(len(functions), 35)

        def bench(name, label, prepare, repeats=11, raises=None):
            self.assertIn(name, functions)
            if caseFilter and label != caseFilter:
                return
            self.assertNotIn((name, label), cases)
            self.assertTrue(3 <= repeats <= 1001)
            original = functions[name]
            measured, outputs = [], set()
            called = False

            def trace(frame, event, arg):
                nonlocal called
                if event == 'call' and frame.f_code is original.__code__:
                    called = True

            try:
                for i in range(repeats+1):
                    with redirect_stdout(io.StringIO()):
                        call, check, cleanup = prepare()
                        try:
                            old = sys.getprofile()
                            if i == 0:
                                sys.setprofile(trace)
                            try:
                                start = time.perf_counter_ns()
                                try:
                                    value = call()
                                except Exception as error:
                                    elapsed = time.perf_counter_ns()-start
                                    if raises is None or not isinstance(error, raises):
                                        raise
                                    value = error
                                else:
                                    elapsed = time.perf_counter_ns()-start
                                    if raises is not None:
                                        self.fail('Expected a raised exception')
                            finally:
                                if i == 0:
                                    sys.setprofile(old)
                            self.assertTrue(called, 'Original function was not called during warmup')
                            result = check(value)
                            self.assertIsInstance(result, str)
                            self.assertTrue(result.strip())
                            if i:
                                measured.append(elapsed)
                                outputs.add(result)
                        finally:
                            if cleanup is not None:
                                cleanup()
            except Exception as error:
                print('EDGE_FAILED', name, label, type(error).__name__, flush=True)
                raise
            cases.add((name, label))
            counts[name] += 1
            print('EDGE_RESULT '+json.dumps(dict(
                name=name, line=original.__code__.co_firstlineno,
                signature=str(inspect.signature(original)), case=label, output=sorted(outputs),
                samples_ns=measured, median_ns=statistics.median(measured)),
                ensure_ascii=False, separators=(',', ':')), flush=True)

        for group in TARGETS:
            if not selection or group == selection:
                module = 'edge_worker_storage' if group == 'storage' else 'edge_'+group
                importlib.import_module(module).run(bench)
        if caseFilter:
            self.assertEqual(len(cases), 1, 'Expected one matching case in the selected group')
        else:
            self.assertEqual(set(counts), set(functions))
            self.assertTrue(min(counts.values()) >= 2, str(counts))
        print(f'EDGE_COMPLETE functions={len(counts)} cases={len(cases)}', flush=True)
