"""Offline replay of the unchanged simulator against pinned Git source.

Run only through tests/run_tests.py.  No clock, simulator method, strategy,
analyzer, sizing, margin, fee or slippage implementation is replaced.  Git
source is compiled in memory; external fetch/save/export IO is in memory.
"""
import copy
import importlib
import io
import json
import os
import statistics
import subprocess
import sys
import gc
import tracemalloc
import time
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock


_PROJECT = Path(__file__).resolve().parents[2]
_SOURCE = 'src/research/core/simulation/simulation.py'
_REVISION = '7156ed7'
_BEGIN = 1767225600
_SYMBOL = 'BTCUSDT'


def _originalModule(revision = _REVISION):
    source = subprocess.check_output(
        ['git', '--no-replace-objects', 'show', revision + ':' + _SOURCE],
        cwd = _PROJECT).decode('utf-8-sig')
    module = types.ModuleType('research.core.simulation._paths_original')
    module.__file__ = str(_PROJECT / _SOURCE)
    module.__package__ = 'research.core.simulation'
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


class _MemoryIPC:
    """Transport boundary: production callbacks receive deterministic records."""
    def __init__(self, rows):
        self.rows = rows
        self.requests = []
        self.pending = []

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler):
        requestID = len(self.requests) + 1
        self.requests.append((targetProcess, functionID, copy.deepcopy(functionParams)))
        if farrHandler is not None:
            self.pending.append((requestID, targetProcess, functionID,
                                 copy.deepcopy(functionParams), farrHandler))
        return requestID

    def respond(self):
        pending, self.pending = self.pending, []
        for requestID, target, functionID, params, callback in pending:
            if functionID in ('fetchMarketData', 'fetchMarketDataArrays'):
                begin, end = params['fetchRange']
                data = [row for row in self.rows.get(params['target'], ()) if begin <= row[0] <= end]
                if functionID == 'fetchMarketDataArrays':
                    from research.core.simulation.gpu.market_input import array_payload
                    data = array_payload(data, params['target'])
                result = {'result': 'SDF', 'data': copy.deepcopy(data), 'fetchRange': (begin, end)}
            elif functionID == 'saveSimulationData':
                result = {'simulationCode': params['simulationCode'], 'saveResult': True, 'errorMsg': None}
            else:
                raise AssertionError('Unexpected external callback: ' + functionID)
            callback(responder = target, requestID = requestID, functionResult = result)


def _configuration(*, ticks = 120, isolated = True, orderType = 'MARKET',
                   slippage = False, stop = None, export = False):
    from research.core.cli.simulation_input import validate
    source = json.loads((_PROJECT / 'scripts/research/simulation/example.json').read_text(encoding = 'utf-8'))
    source['simulationCode'] = 'offline_paths'
    source['simulationRange'] = [_BEGIN, _BEGIN + ticks * 60]
    source['considerSlippage'] = slippage
    position = source['positions'][_SYMBOL]
    position.update(isolated = isolated, leverage = 2, weightedAssumedRatio = 2)
    position['dataRanges']['kline'] = [[_BEGIN, _BEGIN + ticks * 60]]
    position['firstOpenTSs']['kline'] = _BEGIN
    asset = source['assets']['USDT']
    asset['weightedAssumedRatio'] = 2
    asset['_positionSymbols_isolated'] = [_SYMBOL] if isolated else []
    asset['_positionSymbols_crossed'] = [] if isolated else [_SYMBOL]
    config = source['tradeConfigurations']['PASSIVE']
    config.update(isolated = isolated, leverage = 2, orderType = orderType,
                  fullStopLossImmediate = stop,
                  orderOffset = None if orderType == 'MARKET' else 0.0005,
                  teff_functionParams = [0, 0.15, 1, 0, 0.15, 1])
    analysis = source['currencyAnalysisConfigurations']['SMA20']['0']
    analysis.update(SMA_0_NSamples = 3, SWING_Master = True,
                    SWING_0_LineActive = True, SWING_0_SwingRange = 0.005)
    result = validate(source)
    # Direct worker compatibility, including the pinned pre-removal worker.
    result['analysisExport'] = export
    return result


def _rows(ticks):
    rows = []
    for index in range(ticks + 1):
        # Repeated rises and falls produce actual SWING/TEF position changes.
        phase = index % 20
        price = 100 + (phase if phase <= 10 else 20 - phase) * 0.5
        timestamp = _BEGIN + index * 60
        rows.append((timestamp, timestamp + 59, price, price + 0.4, price - 0.4,
                     price + (0.1 if phase < 10 else -0.1), 10, 20.0,
                     20 * price, 10.0, 10 * price, True, 0))
    return {'kline': rows}


def _fixture(module, **options):
    ticks = options.get('ticks', 120)
    params = _configuration(**options)
    before = copy.deepcopy(params)
    ipc = _MemoryIPC(_rows(ticks))
    simulation = module.Simulation(path_project = str(_PROJECT), simulatorIndex = 0,
                                   ipcA = ipc, creationTime = _BEGIN, **params)
    simulation.start()
    ipc.respond()
    if simulation.getStatus() != 'PROCESSING':
        raise AssertionError('Simulation startup failed: ' + str(simulation.__dict__))
    return simulation, ipc, params, before


def _complete(simulation, ipc):
    for _ in range(10000):
        if simulation.getStatus() == 'COMPLETED':
            return
        if simulation.getStatus() == 'ERROR':
            raise AssertionError('Production simulation raised: ' + str(simulation.__dict__))
        simulation.process()
        ipc.respond()
    raise AssertionError('Production simulation did not reach its save callback')


def _snapshot(simulation, ipc):
    # Order identifiers contain the real monotonic clock. Normalize only that
    # identifier in observations, preserving symbol, references and all values.
    orderIDs = {}
    def canonical(value):
        if isinstance(value, tuple) and len(value) == 2 and value[0] == _SYMBOL and isinstance(value[1], int):
            if value not in orderIDs:
                orderIDs[value] = (_SYMBOL, len(orderIDs) + 1)
            return orderIDs[value]
        if isinstance(value, dict):
            return {canonical(key): canonical(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(canonical(item) for item in value)
        if isinstance(value, set):
            return frozenset(canonical(item) for item in value)
        from collections import deque
        if isinstance(value, deque):
            return tuple(canonical(item) for item in value)
        return value
    fields = ('assets', 'positions', 'orders', 'tradeLogs', 'periodicReports',
              'simulationSummary', 'status', 'procStatus', 'completion',
              'nextAnalysisTarget', 'errorMsg', 'data_raw', 'data_agg',
              'data_timestamps', 'data_lastPrepared')
    state = {name: getattr(simulation, '_Simulation__' + name) for name in fields}
    # Only the removed, empty legacy export accumulator is excluded.
    # Unexpected export contents and every other position field remain strict.
    emptyExport = {'indexIdentifier': None, 'linearizedAnalysisKeys': None, 'data': []}
    state['positions'] = {symbol: {key: value for key, value in position.items()
                                   if not (key == 'AE' and value == emptyExport)}
                          for symbol, position in state['positions'].items()}
    # Completion updates occur at real 100 ms scheduling boundaries. Their final
    # value is compared above; all non-progress transport requests are exact.
    requests = [request for request in ipc.requests
                if not (request[1] == 'onSimulationUpdate' and request[2]['updateType'] == 'COMPLETION')]
    requests = [(request[0], request[1], {key: value for key, value in request[2].items() if key != 'analysisExport'}, *request[3:]) for request in requests]
    return canonical({'state': state, 'requests': requests})


def _prepareDirect(module, case, *, positiveRemainder = False, liquidationState = None):
    simulation, ipc, params, before = _fixture(module, ticks = 8, isolated = case != 'cross_account')
    simulation._Simulation__prepareData(_BEGIN, _BEGIN + 8 * 60)
    simulation._Simulation__updateAccount(_BEGIN)
    def handler(action, side, quantity = 0.5, orderType = 'MARKET', strategyID = 'custom', price = 100):
        return {'type': action, 'side': side, 'sizeType': 'QUANTITY', 'sizeValue': quantity,
                'tefVal': quantity, 'orderType': orderType, 'price': price,
                'reduceOnly': action in ('EXIT', 'CLEAR'), 'strategyID': strategyID,
                'tradeConfigurationCode': 'PASSIVE', 'expiration': None, 'timestamp': _BEGIN}
    position = simulation._Simulation__positions[_SYMBOL]
    def execute(item, timestamp = _BEGIN):
        position['_tradeHandlers'].append(item)
        simulation._Simulation__processTradeHandlers(_SYMBOL, timestamp)
        filled = simulation._Simulation__processTrades(_SYMBOL, timestamp)
        simulation._Simulation__updateAccount(timestamp)
        return filled
    def operation():
        results = []
        if case == 'allocation':
            results.append(simulation._Simulation__allocateBalance(_SYMBOL, False))
            results.append(simulation._Simulation__allocateBalance(_SYMBOL, True))
            results.append(simulation._Simulation__allocateBalance(_SYMBOL, True))
            simulation._Simulation__releaseAllocatedBalance(_SYMBOL)
        elif case == 'pending_cancel':
            results.append(execute(handler('ENTRY', 'BUY', orderType = 'LIMIT', price = 50)))
            results.append(bool(position['_orderCreationRequest']))
            position['_tradeHandlers'].append(handler('CANCEL', 'BUY', 0))
            simulation._Simulation__processTradeHandlers(_SYMBOL, _BEGIN + 60)
            results.append(position['_orderCreationRequest'])
        else:
            results.append(execute(handler('ENTRY', 'BUY')))
            results.append(execute(handler('ENTRY', 'BUY', 0.25)))
            results.append(execute(handler('EXIT', 'SELL', 0.25), _BEGIN + 60))
            if case == 'liquidation':
                if positiveRemainder:
                    position['liquidationPrice'] = 101.0
                else:
                    # A falling market reaches the account's calculated liquidation
                    # price. Keep the positive-remainder regression separate.
                    price = position['liquidationPrice']
                    if price is None or price <= 0:
                        raise AssertionError('Expected a positive liquidation price')
                    klines = simulation._Simulation__data_raw[_SYMBOL]['kline']
                    row = list(klines[_BEGIN + 120])
                    row[2:6] = [price, price + 0.4, price - 0.4, price]
                    klines[_BEGIN + 120] = tuple(row)
                isolatedBefore = position['isolatedWalletBalance']
                if liquidationState is not None:
                    liquidationState.update(position = copy.deepcopy(position),
                                            asset = copy.deepcopy(simulation._Simulation__assets['USDT']))
                results.append(simulation._Simulation__processTrades(_SYMBOL, _BEGIN + 120))
                simulation._Simulation__updateAccount(_BEGIN + 120)
                log = simulation._Simulation__tradeLogs[-1]
                if not results[-1] or log['logicSource'] != 'LIQUIDATION' or position['quantity'] != 0:
                    raise AssertionError('Liquidation fixture did not liquidate its position')
                if not positiveRemainder and max(isolatedBefore + log['profit'] - log['tradingFee'], 0) != 0:
                    raise AssertionError('Pinned comparison requires zero liquidation remainder')
            else:
                results.append(execute(handler('CLEAR', 'SELL'), _BEGIN + 120))
            simulation._Simulation__updateWalletBalanceTrendAnalysis(_BEGIN + 120)
            simulation._Simulation__updatePeriodicReport(_BEGIN + 120)
            simulation._Simulation__simulationSummary = simulation._Simulation__generateSimulationSummary()
        return results
    return operation, simulation, ipc, params, before


class DenseMarketInputTests(unittest.TestCase):
    def test_complete_transport_arrays_are_reused_and_sparse_GR_dummies_match(self):
        import numpy
        from research.core.simulation.gpu.market_input import array_payload, build_dense_raw, DenseMarketTable
        from research.core.simulation.simulation import DUMMYFRAMES
        rows = _rows(4)['kline'][:4]
        payload = array_payload(rows, 'kline')
        positions = {_SYMBOL: {'GR': (_BEGIN, _BEGIN + 239)}}
        raw = build_dense_raw(positions, _BEGIN, _BEGIN + 239, {_SYMBOL: {'kline': [payload]}})
        self.assertIsInstance(raw[_SYMBOL]['kline'], DenseMarketTable)
        self.assertIs(raw[_SYMBOL]['kline'].rows, payload['values'])
        self.assertEqual(tuple(raw[_SYMBOL]['kline']), tuple(row[0] for row in rows))
        self.assertEqual(raw[_SYMBOL]['kline'][_BEGIN + 60], rows[1])
        self.assertEqual(raw[_SYMBOL]['depth'][_BEGIN + 60], (_BEGIN + 60, _BEGIN + 119) + DUMMYFRAMES['depth'])
        self.assertEqual(raw[_SYMBOL]['depth'].rows.dtype, numpy.float64)
        # A fetched row outside GR stays present; unqueried rows outside GR do not.
        positions[_SYMBOL]['GR'] = (_BEGIN + 60, _BEGIN + 119)
        sparse = array_payload([rows[0], rows[1], rows[0]], 'kline')
        raw = build_dense_raw(positions, _BEGIN, _BEGIN + 239, {_SYMBOL: {'kline': [sparse]}})
        self.assertEqual(tuple(raw[_SYMBOL]['kline']), (_BEGIN, _BEGIN + 60))
        self.assertEqual(tuple(raw[_SYMBOL]['depth']), (_BEGIN + 60,))
        self.assertFalse(raw[_SYMBOL]['depth'].has_real_source(0))
        self.assertTrue(raw[_SYMBOL]['kline'].has_real_source(0))

    def test_array_transport_rejects_invalid_shapes_keys_and_range(self):
        import numpy
        from research.core.simulation.gpu.market_input import array_payload, build_dense_raw
        positions = {_SYMBOL: {'GR': (_BEGIN, _BEGIN + 239)}}
        for change in ('dtype', 'shape', 'order', 'range'):
            payload = array_payload(_rows(4)['kline'][:4], 'kline')
            if change == 'dtype':
                payload['values'] = payload['values'].astype(numpy.float32)
            elif change == 'shape':
                payload['values'] = payload['values'][:, :-1].copy()
            elif change == 'order':
                payload['timestamps'] = payload['timestamps'][::-1].copy()
            else:
                payload['timestamps'] += 1
                payload['values'][:, 0] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_dense_raw(positions, _BEGIN, _BEGIN + 239, {_SYMBOL: {'kline': [payload]}})


    def test_dense_GPU_inputs_match_dictionary_IVP_and_NNA_across_chunks(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.market_input import array_payload, build_dense_raw
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        class Model:
            def getInputs(self):
                return [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'minmax'}]
            def getNKlines(self): return 3
            def getDevice(self): return 'cuda'
            def forward(self, inputData): return inputData[:, -1, :1] * .1 + .4
        ivp = {'nSamples': 5, 'gammaFactor': .1, 'deltaFactor': 1.,
               'prominence': .01, 'distance': 2, 'height': 0.}
        features = {_SYMBOL: (
            FeatureSpec('profile', 0, 'indicator', 'NB0', 'IVP', tuple(ivp.items())),
            FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'saved'),), closed=False))}
        precision = {_SYMBOL: {'price': 2, 'quantity': 3, 'quote': 2}}
        dictionary = StreamingAnalysis(precision, features, models={'saved': Model()})
        dense = StreamingAnalysis(precision, features, models={'saved': Model()})
        rows, start = _rows(24)['kline'][:24], 0
        missing = list(rows[8])
        missing[5] = None
        rows[8] = tuple(missing)
        try:
            for stop in (1, 4, 5, 13, 24):
                chunk = rows[start:stop]
                begin, end = chunk[0][0], chunk[-1][0] + 59
                arrays = build_dense_raw({_SYMBOL: {'GR': (begin, end)}}, begin, end,
                    {_SYMBOL: {'kline': [array_payload(chunk, 'kline')]}})
                expected = dictionary.prepare({_SYMBOL: {'kline': {row[0]: row for row in chunk}}})
                actual = dense.prepare(arrays)
                self.assertEqual(actual.timestamps, expected.timestamps)
                torch.testing.assert_close(actual.prices, expected.prices, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(actual.features, expected.features, rtol=0, atol=0, equal_nan=True)
                start = stop
        finally:
            dictionary.clear()
            dense.clear()


class SimulationPathsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = _originalModule()
        cls.current = importlib.import_module('research.core.simulation.simulation')

    @unittest.skipUnless(os.environ.get('ATM_GPU_PREPARE_BENCHMARK') == 'confirm', 'Opt-in GPU input benchmark')
    def testGPUPreparationCost(self):
        """Measure only the preparation step for 60 daily blocks, including dummy filling."""
        before = _originalModule('7475076')
        samples = {'before': [], 'after': []}
        day = 1440
        ticks = 60 * day
        rows = _rows(ticks)
        for iteration in range(4):
            order = [('before', before), ('after', self.current)]
            for name, module in (reversed(order) if iteration % 2 else order):
                params = _configuration(ticks = ticks)
                params.update(device = 'GPU', precision = 64)
                next(iter(params['tradeConfigurations'].values())).update(strategyType = 'example_momentum',
                    strategyParams = {'threshold': .0001, 'quantity': .001})
                ipc = _MemoryIPC({})
                sim = module.Simulation(path_project = str(_PROJECT), simulatorIndex = 0, ipcA = ipc,
                                        creationTime = _BEGIN, **params)
                sim.start()
                self.assertEqual(sim.getStatus(), 'PROCESSING', sim._Simulation__errorMsg)
                elapsed = 0
                for block in range(60):
                    first = _BEGIN + block * day * 60
                    last = first + day * 60 - 1
                    # Feed the same received minute rows; time only dummy filling.
                    raw = sim._Simulation__data_raw[_SYMBOL]['kline']
                    raw.update({row[0]: row for row in rows['kline'][block * day:(block + 1) * day]})
                    start = time.perf_counter_ns()
                    sim._Simulation__prepareData(first, last)
                    elapsed += time.perf_counter_ns() - start
                self.assertEqual(len(sim._Simulation__data_raw[_SYMBOL]['kline']), ticks)
                self.assertEqual(len(sim._Simulation__data_raw[_SYMBOL]['depth']), ticks)
                if iteration:
                    samples[name].append(elapsed / 1e6)
                del sim, ipc
        for name, values in samples.items():
            duration = statistics.median(values)
            print('GPU_PREPARE', name, values, 'median_ms', duration, 'KIPS', ticks / duration, flush = True)

    def testGPUPreparationMatchesCPUWithoutRawTimestampQueues(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.simulation import DUMMYFRAMES
        rows = _rows(4)['kline']
        replacement = list(rows[1])
        replacement[5] = 123.0
        received = [rows[3], rows[1], rows[0], tuple(replacement)]
        outputs = []
        for device in ('CPU', 'GPU'):
            params = _configuration(ticks = 4)
            params.update(device = device, precision = 64)
            next(iter(params['tradeConfigurations'].values())).update(strategyType = 'example_momentum',
                strategyParams = {'threshold': .0001, 'quantity': .001})
            ipc = _MemoryIPC({'kline': received})
            sim = self.current.Simulation(path_project = str(_PROJECT), simulatorIndex = 0,
                                          ipcA = ipc, creationTime = _BEGIN, **params)
            sim.start()
            self.assertEqual(sim.getStatus(), 'PROCESSING', sim._Simulation__errorMsg)
            ipc.respond()
            sim._Simulation__prepareData(_BEGIN, _BEGIN + 4 * 60 - 1)
            raw = sim._Simulation__data_raw[_SYMBOL]
            timestamps = sim._Simulation__data_timestamps[_SYMBOL]['raw']
            self.assertEqual(raw['kline'][_BEGIN + 60], tuple(replacement))
            self.assertEqual(raw['kline'][_BEGIN + 120],
                             (_BEGIN + 120, _BEGIN + 179) + DUMMYFRAMES['kline'])
            self.assertEqual(sim._Simulation__data_lastPrepared, _BEGIN + 4 * 60 - 1)
            if device == 'CPU':
                for target, values in raw.items():
                    self.assertEqual(list(timestamps[target]), sorted(values))
            else:
                self.assertEqual(timestamps, {})
            outputs.append((raw, sim._Simulation__data_lastPrepared))
        self.assertEqual(outputs[0], outputs[1])

    def testProcessActualAnalysisStrategyFillAccountAndSave(self):
        cases = ({}, {'isolated': False}, {'orderType': 'LIMIT'},
                 {'slippage': True}, {'stop': 0.002})
        for options in cases:
            outputs = []
            for module in (self.original, self.current):
                simulation, ipc, params, before = _fixture(module, **options)
                calls = Counter()
                def observe(frame, event, arg):
                    if event == 'call':
                        calls[frame.f_code.co_name] += 1
                previous = sys.getprofile()
                try:
                    sys.setprofile(observe)
                    _complete(simulation, ipc)
                finally:
                    sys.setprofile(previous)
                self.assertEqual(params, before, 'Constructor inputs changed')
                self.assertGreater(len(simulation._Simulation__tradeLogs), 0)
                self.assertEqual(len([r for r in ipc.requests if r[1] == 'saveSimulationData']), 1)
                for method in ('process', '__prepareData', '__handleKlines', '__processTradeHandlers',
                               '__processTrades', '__processTrade', '__updateAccount',
                               '__generateAnalysis', 'analysisGenerator', 'linearizeAnalysis',
                               'evaluateTradingDecision', '__handleAnalysisResults',
                               '__saveTradeLog', '__generateSimulationSummary'):
                    self.assertGreater(calls[method], 0, (options, method))
                outputs.append(_snapshot(simulation, ipc))
            with self.subTest(options = options):
                self.assertEqual(outputs[0], outputs[1])

    def testTEFMinuteCancellationAndGenericPersistenceMatchPinnedSource(self):
        for strategyID in ('tef', 'custom'):
            outputs = []
            for module in (self.original, self.current):
                simulation, ipc, params, before = _fixture(module, ticks = 1)
                simulation._Simulation__prepareData(_BEGIN, _BEGIN + 60)
                simulation._Simulation__updateAccount(_BEGIN)
                simulation._Simulation__orderCreationRequest_generate(
                    _SYMBOL, 'ENTRY', 'LIMIT', 'BUY', 0.5, 50.0, strategyID = strategyID)
                _complete(simulation, ipc)
                self.assertEqual(params, before)
                self.assertEqual(bool(simulation._Simulation__orders), strategyID == 'custom')
                self.assertEqual(simulation._Simulation__positions[_SYMBOL]['_orderCreationRequest'] is not None,
                                 strategyID == 'custom')
                outputs.append(_snapshot(simulation, ipc))
            with self.subTest(strategyID = strategyID):
                self.assertEqual(outputs[0], outputs[1])

    def testLegacyAnalysisExportOptionDoesNotWriteFiles(self):
        simulation, ipc, params, before = _fixture(self.current, ticks = 30, export = True)
        with mock.patch.object(self.current.numpy, 'save', side_effect = AssertionError('Unexpected export')):
            _complete(simulation, ipc)
        self.assertEqual(params, before)

    def testPeakPythonAllocations(self):
        if tracemalloc.is_tracing():
            self.skipTest('Requires a private allocation tracing interval')
        for orderType in ('MARKET', 'LIMIT'):
            peaks = {'original': [], 'current': []}
            for iteration in range(4):
                implementations = [('original', self.original), ('current', self.current)]
                if iteration % 2:
                    implementations.reverse()
                for name, module in implementations:
                    simulation, ipc, params, before = _fixture(module, ticks = 240, orderType = orderType)
                    gc.collect()
                    tracemalloc.start()
                    try:
                        _complete(simulation, ipc)
                        peaks[name].append(tracemalloc.get_traced_memory()[1])
                    finally:
                        tracemalloc.stop()
                    self.assertEqual(params, before)
                    self.assertTrue(simulation._Simulation__tradeLogs)
            print('SIMULATION_PEAK_BYTES', orderType, peaks)

    def testMajorOrderAccountAndLiquidationPathsMatchPinnedSource(self):
        for case in ('allocation', 'isolated_account', 'cross_account', 'pending_cancel', 'liquidation'):
            outputs = []
            for module in (self.original, self.current):
                operation, simulation, ipc, params, before = _prepareDirect(module, case)
                result = operation()
                self.assertEqual(params, before)
                outputs.append((result, _snapshot(simulation, ipc)))
            with self.subTest(case = case):
                self.assertEqual(outputs[0], outputs[1])

    def testIsolatedLiquidationCreditsPositiveRemainderOnlyToCrossWallet(self):
        from research.core.simulation.execution import _TRADINGFEE
        state = {}
        operation, simulation, ipc, params, before = _prepareDirect(
            self.current, 'liquidation', positiveRemainder = True, liquidationState = state)
        operation()
        self.assertEqual(params, before)
        position, asset = state['position'], state['asset']
        precision = params['positions'][_SYMBOL]['precisions']['quote']
        quantity = abs(position['quantity'])
        profit = round(quantity * (101.0 - position['entryPrice']) - position['maintenanceMargin'], precision)
        contractType = params['positions'][_SYMBOL]['contractType']
        fee = round(quantity * 101.0 * _TRADINGFEE[contractType]['MARKET']['DEFAULT'], precision)
        remainder = max(position['isolatedWalletBalance'] + profit - fee, 0)
        self.assertGreater(remainder, 0)
        isolated = round(asset['isolatedWalletBalance'] - position['isolatedWalletBalance'], precision)
        cross = round(asset['crossWalletBalance'] + remainder, precision)
        wallet = cross + isolated
        actual = simulation._Simulation__assets['USDT']
        self.assertEqual(actual['isolatedWalletBalance'], isolated)
        self.assertEqual(actual['crossWalletBalance'], cross)
        self.assertEqual(actual['walletBalance'], wallet)
        self.assertEqual(simulation._Simulation__positions[_SYMBOL]['isolatedWalletBalance'], 0)
        logs = [log for log in simulation._Simulation__tradeLogs if log['logicSource'] == 'LIQUIDATION']
        self.assertEqual(len(logs), 1)
        log = logs[0]
        for field, expected in {'timestamp': _BEGIN + 120, 'side': 'SELL', 'price': 101.0,
                                'quantity': quantity, 'profit': profit, 'tradingFee': fee,
                                'totalQuantity': 0, 'entryPrice': None, 'walletBalance': wallet}.items():
            self.assertEqual(log[field], expected, field)
        reports = [report['USDT'] for report in simulation._Simulation__periodicReports.values()]
        self.assertEqual(sum(report['nTrades_liquidation'] for report in reports), 1)
        self.assertEqual(reports[-1]['walletBalance_close'], wallet)

    def testAlternatingPinnedAndCurrentBenchmark(self):
        rounds = int(os.environ.get('ATM_SIMULATION_BENCHMARK_ROUNDS', '7'))
        self.assertGreaterEqual(rounds, 3)
        cases = ('process_market', 'process_limit', 'allocation', 'isolated_account',
                 'cross_account', 'pending_cancel', 'liquidation')
        for case in cases:
            samples = {'original': [], 'current': []}
            expected = None
            for iteration in range(rounds + 1):
                # Discard one warmup pair; alternate the first implementation.
                implementations = [('original', self.original), ('current', self.current)]
                if iteration % 2:
                    implementations.reverse()
                for name, module in implementations:
                    if case.startswith('process_'):
                        options = {'ticks': 240, 'orderType': 'LIMIT' if case.endswith('limit') else 'MARKET'}
                        simulation, ipc, params, before = _fixture(module, **options)
                        operation = lambda: _complete(simulation, ipc)
                    else:
                        operation, simulation, ipc, params, before = _prepareDirect(module, case)
                    begin = time.perf_counter_ns()
                    result = operation()
                    elapsed = time.perf_counter_ns() - begin
                    output = (result, _snapshot(simulation, ipc))
                    self.assertEqual(params, before)
                    if expected is None:
                        expected = output
                    else:
                        self.assertEqual(output, expected, (case, name, iteration))
                    if iteration:
                        samples[name].append(elapsed / 1e6)
            report = {'case': case, 'rounds': rounds, 'unit': 'ms',
                      'equalInputs': True, 'equalOutputs': True}
            for name, values in samples.items():
                report[name] = {'mean': statistics.mean(values), 'median': statistics.median(values),
                                'minimum': min(values), 'maximum': max(values), 'samples': values}
            report['currentOverOriginalMedian'] = report['current']['median'] / report['original']['median']
            print('SIMULATION_PATH_BENCHMARK ' + json.dumps(report, sort_keys = True), flush = True)
