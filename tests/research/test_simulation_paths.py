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


class PublicGpuInputTests(unittest.TestCase):
    def testRecordedTargetsRequireExactSymbolTimeOrderAndFiniteExposure(self):
        import numpy as np
        from research.core.simulation.gpu_replay import _load_external_inputs
        configuration = {'gpuInputs': dict(symbol=_SYMBOL, analysis='recorded.npy', timestamps='minutes.npy')}
        fields = ('GPU_DIRECTION', 'GPU_TARGET')
        times = np.arange(_BEGIN, _BEGIN + 180, 60, dtype=np.int64)
        values = np.array([[1., .25], [-1., .5], [0., 0.]])
        def load(timestamps, analysis):
            with mock.patch('research.core.cli.gpu_jobs.safe_path', return_value=_PROJECT / 'recorded.npy'), \
                 mock.patch('numpy.load', side_effect=(analysis, timestamps)) as read:
                result = _load_external_inputs(_PROJECT, _SYMBOL, configuration, fields, _BEGIN, _BEGIN+180)
                self.assertTrue(all(call.kwargs == dict(allow_pickle=False, mmap_mode='r') for call in read.call_args_list))
                return result
        actual_times, actual_values = load(times, values)
        np.testing.assert_array_equal(actual_times, times)
        np.testing.assert_array_equal(actual_values, values)
        for invalid in (times[::-1], times[:-1], times.astype(float), times+60):
            with self.subTest(timestamps=invalid), self.assertRaises(ValueError):
                load(invalid, values)
        for invalid in (np.array([[1., float('nan')]] * 3), np.array([[1., 1.1]] * 3), values[:,:1]):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                load(times, invalid)
        with self.assertRaisesRegex(ValueError, 'symbol'):
            _load_external_inputs(_PROJECT, 'ETHUSDT', configuration, fields, _BEGIN, _BEGIN+180)

    def testStandaloneTargetAndSmaMatchExistingGpuEvaluator(self):
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        from research.core.simulation.simulation import Simulation
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import target_strategy
        from research.core.cli.gpu_market import build_sma_analysis
        ticks = 32
        times = np.arange(_BEGIN, _BEGIN+ticks*60, 60, dtype=np.int64)
        recorded = np.array([[1. if i < 16 else -1., .25] for i in range(ticks)])
        for strategy in ('target', 'sma'):
            params = _configuration(ticks=ticks)
            params.update(device='GPU', precision=64)
            tc = params['tradeConfigurations']['PASSIVE']
            tc.update(strategyType=strategy, strategyParams={'scale': .5})
            if strategy == 'sma': tc['strategyParams']['nSamples'] = 7
            else: tc['gpuInputs'] = dict(symbol=_SYMBOL, analysis='recorded.npy', timestamps='minutes.npy')
            ipc = _MemoryIPC(_rows(ticks))
            simulation = Simulation(str(_PROJECT), 0, ipc, creationTime=_BEGIN, **params)
            # Only recorded-file IO is replaced. Price preparation, strategy,
            # analysis, CUDA execution and reporting are the real implementations.
            with mock.patch('research.core.simulation.gpu_replay._load_external_inputs', return_value=(times, recorded)):
                simulation.start()
            self.assertEqual(simulation.getStatus(), 'PROCESSING', simulation._Simulation__errorMsg)
            configs = simulation._Simulation__gpuSettings['configs']
            candles = torch.tensor([_rows(ticks)['kline'][:ticks]], dtype=torch.float64, device='cuda')[:, :, :11]
            prices = candles[:, :, 2:6].contiguous()
            if strategy == 'sma':
                build = build_sma_analysis(candles, prices, configs, (_SYMBOL,), 64*2**20)
                try: features = build({_SYMBOL: {'nSamples': 7}})
                finally: build.close()
            else:
                features = torch.tensor(recorded[None], dtype=torch.float64, device='cuda')
            expected = GPUSimulator().evaluate(prices, features, [[.5]], configs,
                strategy=target_strategy(), initial_balance=params['assets']['USDT']['initialWalletBalance'],
                precision=64, timestamps=torch.tensor(times, device='cuda'))
            _complete(simulation, ipc)
            saved = next(payload for _,function,payload in ipc.requests if function=='saveSimulationData')
            self.assertTrue(saved['tradeLogs'])
            self.assertEqual(saved['simulationSummary']['USDT']['walletBalance_final'], float(expected.field('wallet_balance')[0]))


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
    # Both workers use their native defaults for this non-neural fixture.
    if result.pop('inferencePrecision') != 32:
        raise AssertionError('Research inference must default to FP32')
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
    for _, function, payload, *_ in requests:
        if function == 'saveSimulationData':
            if hasattr(simulation,'_Simulation__inferencePrecision'):
                if payload['inferencePrecision'] != 32:
                    raise AssertionError('Unexpected CPU inference precision in saved settings')
            else:
                # The historical worker predates this field and always used FP32 inference.
                payload.setdefault('inferencePrecision',32)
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


class GPUSimulationBufferTests(unittest.TestCase):
    def test_mixed_symbols_two_buffers_match_single_with_one_minute_residual(self):
        import torch
        from research.core.simulation.simulation import Simulation
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        ticks = 2881
        outputs = []
        for count in (1, 2):
            params = _configuration(ticks=ticks)
            params.update(device='GPU', precision=64, gpuChunkDays=1)
            params['positions']['ETHUSDT'] = copy.deepcopy(params['positions'][_SYMBOL])
            for position in params['positions'].values():
                position['assumedRatio'] = .5
            params['positions']['ETHUSDT']['tradeConfigurationCode'] = 'SMA'
            params['tradeConfigurations']['SMA'] = dict(params['tradeConfigurations']['PASSIVE'],
                strategyType='sma', strategyParams={'scale': .25, 'nSamples': 3})
            params['assets']['USDT']['_positionSymbols_isolated'] = [_SYMBOL, 'ETHUSDT']
            ipc = _MemoryIPC(_rows(ticks))
            simulation = Simulation(str(_PROJECT), 0, ipc, creationTime=_BEGIN, **params)
            simulation.setGPUBufferCount(count)
            simulation.start()
            _complete(simulation, ipc)
            diagnostics = simulation.getGPUBufferDiagnostics()
            self.assertEqual(diagnostics['actual'], count, diagnostics)
            self.assertEqual(diagnostics['prepared_chunks'], 3)
            self.assertEqual(diagnostics['overlap_count'], 0 if count == 1 else 2)
            self.assertIsNone(simulation._Simulation__gpuPending)
            outputs.append(next(payload for _, function, payload in ipc.requests if function == 'saveSimulationData'))
        self.assertTrue(outputs[0]['tradeLogs'])
        self.assertEqual(outputs[0], outputs[1])

    def test_cancellation_releases_prepared_buffer_and_events(self):
        import torch
        from research.core.simulation.simulation import Simulation
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        params = _configuration(ticks=1441)
        params.update(device='GPU', precision=64, gpuChunkDays=1)
        ipc = _MemoryIPC(_rows(1441))
        simulation = Simulation(str(_PROJECT), 0, ipc, creationTime=_BEGIN, **params)
        simulation.setGPUBufferCount(2)
        simulation.start()
        ipc.respond()
        simulation.process()
        self.assertIsNotNone(simulation._Simulation__gpuPending)
        simulation.closeMarketTransport()
        self.assertIsNone(simulation._Simulation__gpuPending)
        self.assertIsNone(simulation._Simulation__gpuAnalysisStream)
        self.assertEqual(simulation._Simulation__gpuConsumed, [None, None])
        self.assertFalse(any(function == 'saveSimulationData' for _, function, _ in ipc.requests))

    def test_buffer_selection_is_validated_before_start(self):
        from research.core.simulation.gpu_replay import Simulation
        simulation = Simulation()
        for invalid in (0, 3, True, 1., '2'):
            with self.subTest(count=invalid), self.assertRaises(ValueError):
                simulation.setGPUBufferCount(invalid)
        for count in (None, 1, 2):
            simulation.setGPUBufferCount(count)
        simulation._Simulation__gpuSettings = {}
        with self.assertRaises(RuntimeError):
            simulation.setGPUBufferCount(1)

    def test_memory_pressure_stops_job_without_reducing_two_buffers(self):
        import torch
        from research.core.simulation.simulation import Simulation
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        params = _configuration(ticks=1441)
        params.update(device='GPU', precision=64, gpuChunkDays=1)
        ipc = _MemoryIPC(_rows(1441))
        simulation = Simulation(str(_PROJECT), 0, ipc, creationTime=_BEGIN, **params)
        simulation.setGPUBufferCount(2)
        simulation.start()
        ipc.respond()
        simulation.process()
        ipc.respond()
        real_info = torch.cuda.mem_get_info
        queries = []
        def memory_pressure(*args, **kwargs):
            queries.append(True)
            free, total = real_info(*args, **kwargs)
            return (0, total) if len(queries) == 1 else (free, total)
        # Only the scheduler's available-memory observation changes. Actual
        # tensors, analysis continuation, orders and trading math stay native.
        with mock.patch('torch.cuda.mem_get_info', side_effect=memory_pressure):
            simulation.process()
        self.assertEqual(simulation.getStatus(), 'ERROR')
        self.assertIn('not reduced automatically', simulation._Simulation__errorMsg)
        diagnostics = simulation.getGPUBufferDiagnostics()
        self.assertEqual(diagnostics['actual'], 2)
        self.assertIsNone(diagnostics['fallback_reason'])
        self.assertEqual(diagnostics['overlap_count'], 0)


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


class SimulationStateDiagnosticsTests(unittest.TestCase):
    def _runReplay(self, consumer=None):
        from research.core.simulation.simulation import Simulation
        ipc = _MemoryIPC(_rows(48))
        sim = Simulation(str(_PROJECT), 0, ipc, creationTime=_BEGIN, **_configuration(ticks=48))
        if consumer is not None:
            sim.setStateDiagnostics(consumer)
        sim.start()
        self.assertEqual(sim.getStatus(), 'PROCESSING', sim._Simulation__errorMsg)
        ipc.respond()
        _complete(sim, ipc)
        saves = [payload for _, name, payload in ipc.requests if name == 'saveSimulationData']
        self.assertEqual(len(saves), 1)
        self.assertTrue(saves[0]['tradeLogs'])
        return sim, ipc, saves[0]

    def testCpuStateDiagnosticsMatchLedgerAndPreserveSavedResults(self):
        from research.core.simulation.state_diagnostics import SimulationState, first_state_mismatch
        plain, plain_ipc, plain_saved = self._runReplay()
        rows = []
        traced, traced_ipc, traced_saved = self._runReplay(rows.append)
        self.assertEqual(_snapshot(plain, plain_ipc)['state'], _snapshot(traced, traced_ipc)['state'])
        for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
            self.assertEqual(plain_saved[field], traced_saved[field], field)
        self.assertEqual(plain.getStateDiagnosticsStatus(),
                         dict(active=False, delivered_rows=0, error=None))
        self.assertEqual(traced.getStateDiagnosticsStatus(),
                         dict(active=True, delivered_rows=48, error=None))
        times = list(range(_BEGIN, _BEGIN+48*60, 60))
        self.assertEqual([row.timestamp for row in rows], times)
        initial = plain_saved['assets']['USDT']['initialWalletBalance']
        self.assertEqual(rows[0], SimulationState(_BEGIN, 0, ((_SYMBOL, 0),), (('USDT', initial),)))
        # The ledger is independent evidence of execution time. In particular,
        # a decision at minute t must not appear in the state until its fill.
        expected = []
        for stamp in times:
            fills = [log for log in plain_saved['tradeLogs'] if log['timestamp'] <= stamp]
            expected.append(SimulationState(stamp, len(fills),
                ((_SYMBOL, fills[-1]['totalQuantity'] if fills else 0),),
                (('USDT', fills[-1]['walletBalance'] if fills else initial),)))
        self.assertIsNone(first_state_mismatch(expected, rows))
        self.assertEqual(rows[-1].trade_count, len(plain_saved['tradeLogs']))
        self.assertEqual(dict(rows[-1].wallet_balances)['USDT'],
                         plain_saved['simulationSummary']['USDT']['walletBalance_final'])

    def testCpuStateDiagnosticConsumerFailurePreservesResults(self):
        from contextlib import redirect_stderr
        plain, plain_ipc, plain_saved = self._runReplay()
        delivered = []
        def fail_after_three(row):
            if len(delivered) == 3:
                raise RuntimeError('Expected diagnostic consumer failure')
            delivered.append(row)
        errors = io.StringIO()
        with redirect_stderr(errors):
            failed, failed_ipc, failed_saved = self._runReplay(fail_after_three)
        self.assertEqual(failed.getStatus(), 'COMPLETED')
        self.assertEqual(_snapshot(plain, plain_ipc)['state'], _snapshot(failed, failed_ipc)['state'])
        for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
            self.assertEqual(plain_saved[field], failed_saved[field], field)
        self.assertEqual(len(delivered), 3)
        self.assertEqual(failed.getStateDiagnosticsStatus(), dict(active=False, delivered_rows=3,
            error=dict(type='RuntimeError', message='Expected diagnostic consumer failure', timestamp=_BEGIN+180)))
        self.assertIn('Observation stopped', errors.getvalue())
        self.assertIn('state history is incomplete', errors.getvalue())

    def testFirstStateMismatchUsesTimeAndNamedFinancialFields(self):
        from dataclasses import replace
        from research.core.simulation.state_diagnostics import SimulationState, first_state_mismatch
        rows = [SimulationState(_BEGIN+i*60, i, (('BTCUSDT', .1*i), ('ETHUSDT', -.2*i)),
                                (('USDT', 1000.-i), ('USDC', 500.+i))) for i in range(3)]
        reordered = [replace(row, positions=tuple(reversed(row.positions)),
                             wallet_balances=tuple(reversed(row.wallet_balances))) for row in rows]
        self.assertIsNone(first_state_mismatch(iter(rows), iter(reordered)))
        for field, changed, expected_field, before, after in (
                ('timestamp', rows[1].timestamp+1, 'timestamp', rows[1].timestamp, rows[1].timestamp+1),
                ('trade_count', 9, 'trade_count', 1, 9),
                ('positions', (('ETHUSDT', -.25), ('BTCUSDT', .1)), 'positions.ETHUSDT', -.2, -.25),
                ('wallet_balances', (('USDC', 501.), ('USDT', 998.5)), 'wallet_balances.USDT', 999., 998.5)):
            with self.subTest(field=field):
                changed_rows = [reordered[0], replace(reordered[1], **{field: changed}), reordered[2]]
                result = first_state_mismatch(rows, changed_rows)
                self.assertEqual(result, dict(index=1, timestamp=rows[1].timestamp,
                    field=expected_field, expected=before, observed=after))
        self.assertEqual(first_state_mismatch(rows, rows[:2]), dict(index=2,
            timestamp=rows[2].timestamp, field='row', expected=rows[2], observed=None))
        self.assertEqual(first_state_mismatch(rows[:2], rows), dict(index=2,
            timestamp=rows[2].timestamp, field='row', expected=None, observed=rows[2]))
        slightly_changed = [rows[0], replace(rows[1], positions=(('ETHUSDT', -.20001), ('BTCUSDT', .1))), rows[2]]
        self.assertIsNotNone(first_state_mismatch(rows, slightly_changed))
        self.assertIsNone(first_state_mismatch(rows, slightly_changed, abs_tol=.00002))
        self.assertIsNotNone(first_state_mismatch(rows,
            [rows[0], replace(rows[1], trade_count=2), rows[2]], abs_tol=100))
        def stop_after_difference():
            yield rows[0]
            yield replace(rows[1], trade_count=2)
            raise AssertionError('Comparison consumed beyond the first difference')
        self.assertEqual(first_state_mismatch(rows, stop_after_difference())['index'], 1)


class SimulationPathsTests(unittest.TestCase):
    def testPartialLimitSettingRunsThroughCpuWorkerAndSavedConfiguration(self):
        from research.core.cli.simulation_input import validate
        params = _configuration(ticks=48,orderType='LIMIT')
        params['partialLimitFills'] = True
        rows = _rows(48)
        rows['kline'] = [row[:7] + (.3,row[8],.2) + row[10:] for row in rows['kline']]
        ipc = _MemoryIPC(rows)
        sim = self.current.Simulation(path_project=str(_PROJECT),simulatorIndex=0,creationTime=_BEGIN,ipcA=ipc,**params)
        sim.start()
        ipc.respond()
        _complete(sim,ipc)
        saved = next(payload for _,function,payload in ipc.requests if function=='saveSimulationData')
        from research.core.simulation.results.result_store import writeResult,readResult
        stream = io.BytesIO()
        writeResult(stream,saved['simulationCode'],saved)
        stream.seek(0)
        saved = readResult(stream)['result']
        self.assertIs(saved['partialLimitFills'],True)
        self.assertTrue(saved['tradeLogs'])
        totals = Counter()
        for log in saved['tradeLogs']:
            totals[log['timestamp'],log['side']] += log['quantity']
        for (_,side),quantity in totals.items():
            self.assertLessEqual(quantity,.1 if side=='BUY' else .2)
        source = json.loads((_PROJECT / 'scripts/research/simulation/example.json').read_text(encoding='utf-8'))
        source['partialLimitFills'] = saved['partialLimitFills']
        reloaded = validate(json.loads(json.dumps(source)))
        self.assertIs(reloaded['partialLimitFills'],True)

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


class GPUStreamingWorkTests(unittest.TestCase):
    def test_module_registration_has_owned_state_and_sources(self):
        from research.core.simulation.gpu.plugins import plugins
        registered = plugins()
        self.assertTrue({'SMA', 'EMA', 'WMA', 'VOL', 'BOL', 'NES', 'WOI', 'MFI',
                         'DMIxADX', 'MMACD', 'PSAR', 'SWING', 'TPD', 'IVP', 'NNA'} <= set(registered))
        for code, plugin in registered.items():
            with self.subTest(code=code):
                self.assertEqual(plugin.CODE, code)
                self.assertTrue(plugin.FIELDS)
                if code in ('MST', 'STS') and not (plugin.PATH / 'analysis.cu').is_file():
                    continue
                self.assertTrue((plugin.PATH / 'analysis.cu').is_file())
                if plugin.PARALLEL and code not in ('MST', 'STS'):
                    self.assertTrue((plugin.PATH / plugin.PARALLEL['source']).is_file())

    def test_batched_previews_preserve_exact_arithmetic_and_committed_state(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        from research.core.simulation.gpu.plugins import plugins
        from test_gpu_analysis import PRECISIONS, cudaTables, marketRows
        from test_gpu_indicator_profile import settings
        cases = settings()
        for precision in (32, 64):
            tables = cudaTables(marketRows(bars=160, missing=True), precision=precision)
            for code, plugin in plugins().items():
                if not plugin.PARALLEL:
                    continue
                with self.subTest(precision=precision, code=code):
                    engine = IndicatorContinuation(code, cases[code], PRECISIONS,
                        precision=precision, device='cuda', max_bytes=32 * 1024 * 1024)
                    for warmup in (0, 1, 31):
                        if warmup:
                            engine.advance({name: value[:warmup] for name, value in tables.items()})
                        current = {name: value[40:53] for name, value in tables.items()}
                        before = engine.state.clone()
                        past = {name: value.clone() for name, value in engine.tail.items()}
                        processed = engine.processed
                        expected = {}
                        for index in range(13):
                            values = engine.advance({name: value[index:index+1] for name, value in current.items()}, commit=False)
                            for field, value in values.items():
                                expected.setdefault(field, []).append(value)
                        actual = engine.preview(current)
                        for field in actual:
                            torch.testing.assert_close(actual[field], torch.cat(expected[field]), rtol=0, atol=0, equal_nan=True)
                        self.assertEqual(engine.processed, processed)
                        if processed:
                            torch.testing.assert_close(engine.state, before, rtol=0, atol=0, equal_nan=True)
                        for name in past:
                            torch.testing.assert_close(engine.tail[name], past[name], rtol=0, atol=0, equal_nan=True)
                        # A one-row batch must own a private state allocation too.
                        actual = engine.preview({name: value[:1] for name, value in current.items()})
                        for field in actual:
                            torch.testing.assert_close(actual[field], expected[field][0], rtol=0, atol=0, equal_nan=True)
                        if processed:
                            torch.testing.assert_close(engine.state, before, rtol=0, atol=0, equal_nan=True)

    def test_prefix_aggregate_matches_every_causal_prefix_with_carry_and_missing_sources(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.streaming_aggregate import forming_tables
        from research.core.simulation.gpu.pipeline import _aggregate_cuda
        from test_gpu_analysis import PRECISIONS, cudaTables, marketRows
        from common import constants
        for precision in (32, 64):
            owner = object.__new__(StreamingAnalysis)
            owner.precision, owner.device = precision, 'cuda'
            inputs = cudaTables(marketRows(bars=17, missing=True), precision=precision)
            sources = {name: torch.zeros(17, dtype=torch.int64, device='cuda') for name in inputs}
            for value in sources.values():
                value[[0, 3, 10]] = constants.FORMATTEDDATATYPE_EMPTY
                value[7] = constants.FORMATTEDDATATYPE_DUMMY
            for prefix in (0, 1):
                groups = [(0, 4, 0, 300), (4, 9, 300, 600), (9, 16, 600, 1020)]
                actual = forming_tables(owner, groups, prefix, inputs, sources, PRECISIONS)
                for number, (start, stop, opening, ending) in enumerate(groups):
                    for index in range(start, stop):
                        bounds = owner._device_values([[start + (prefix if number else 0),
                            index + prefix + 1, opening, ending - 1]], dtype=torch.int64)
                        for name in inputs:
                            expected = _aggregate_cuda(inputs[name], sources[name], bounds, name, PRECISIONS)
                            torch.testing.assert_close(actual[name][index:index+1], expected, rtol=0, atol=0, equal_nan=True)

    def test_parallel_timeframes_and_settings_match_single_bar_chunks(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        specs = []
        for interval in (0, 1, 2):
            for closed in (False, True):
                for period in (3, 5):
                    for code in ('EMA', 'WMA', 'MFI'):
                        specs.append(FeatureSpec(str(len(specs)), interval, 'indicator', code, code,
                            (('nSamples', period),), closed=closed))
        features = {'TEST': tuple(specs)}
        rows = marketRows(bars=83, missing=True)
        precisions = {'TEST': PRECISIONS}
        for precision in (32, 64):
            one = StreamingAnalysis(precisions, features, precision=precision)
            many = StreamingAnalysis(precisions, features, precision=precision)
            try:
                expected = []
                for index in range(83):
                    raw = {name: {index*60: value[index*60]} for name, value in rows.items()}
                    expected.append(one.prepare({'TEST': raw}).features)
                actual, start, pool = [], 0, None
                for stop in (2, 7, 19, 23, 57, 83):
                    raw = {name: {stamp: row for stamp, row in value.items() if start*60 <= stamp < stop*60}
                           for name, value in rows.items()}
                    actual.append(many.prepare({'TEST': raw}).features)
                    if pool is None:
                        pool = many._streams
                    else:
                        self.assertIs(many._streams,pool)
                    self.assertEqual(getattr(many, '_work_depth', 0), 0)
                    self.assertIsNone(getattr(many, '_work_thread', None))
                    self.assertFalse(hasattr(many,'_higher_streams'))
                    start = stop
                torch.testing.assert_close(torch.cat(actual, dim=1), torch.cat(expected, dim=1),
                                           rtol=0, atol=0, equal_nan=True)
                self.assertLessEqual(len(set(many._streams.values())), 4)
                self.assertFalse(hasattr(one,'_higher_streams'))
                self.assertIsNot(one._streams,many._streams)
            finally:
                one.clear()
                many.clear()


class GPUStreamingNNADependencyTests(unittest.TestCase):
    def test_models_share_identical_inputs_and_combined_inputs_remain_explicitly_unsupported(self):
        from research.core.simulation.gpu.streaming_nna import _dependencies
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        class Model:
            def getInputs(self):
                return [dict(source='raw', target='kline', field='CLOSEPRICE', normalization='none'),
                        dict(source='raw', target='kline', field='CLOSEPRICE', normalization='minmax')]
            def getNKlines(self): return 3
        specs = {'TEST': tuple(FeatureSpec(code, 0, 'indicator', 'NNA', 'NNA',
                  (('nnCode', code),), closed=False) for code in ('first', 'second'))}
        dependencies, bindings, requests = _dependencies(specs, {'first': Model(), 'second': Model()}, {})
        self.assertEqual(len(dependencies['TEST']), 1)
        self.assertEqual(bindings['TEST'], {'first': [0, 0], 'second': [0, 0]})
        self.assertEqual(len(requests['TEST']), 2)
        class Combined(Model):
            def getInputs(self):
                return [dict(source='combined', target='CUSTOM', field='VALUE', normalization='none')]
        with self.assertRaisesRegex(ValueError, 'combined result inputs'):
            _dependencies(specs, {'first': Combined(), 'second': Model()}, {})


class GPUCombinedStreamingTests(unittest.TestCase):
    def test_unregistered_callbacks_and_cycles_are_rejected_before_replay(self):
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import CombinedSpec, StrategyRegistry
        registry = StrategyRegistry()
        kwargs = dict(precisions={'TEST': {'price': 2, 'quantity': 3, 'quote': 2}},
                      features_by_symbol={'TEST': ()}, registry=registry,
                      analysis_parameters={'TEST': {0: {}}})
        missing = {'TEST': {'CUSTOM': {'analysisType': 'custom', 'dependencies': [
            {'source': 'raw', 'target': 'kline', 'referenceLength': 1}]}}}
        with self.assertRaisesRegex(ValueError, 'No registered GPU combined callback'):
            CombinedStreamingAnalysis(configuration=missing, **kwargs)
        registry.register_combined(CombinedSpec('custom', ('VALUE',), lambda **kwargs: {}))
        cycle = {'TEST': {
            'A': {'analysisType': 'custom', 'dependencies': [dict(source='combined', target='B', referenceLength=1)]},
            'B': {'analysisType': 'custom', 'dependencies': [dict(source='combined', target='A', referenceLength=1)]}}}
        with self.assertRaisesRegex(ValueError, 'Cyclic combined dependency'):
            CombinedStreamingAnalysis(configuration=cycle, **kwargs)

    def test_registered_callbacks_match_existing_deadlines_and_causal_dependency_history(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from common.market_analysis.combined_analysis import CombinedAnalysis
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import CombinedSpec, StrategyRegistry, FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        configuration = {
            'FIRST': dict(analysisType='first', minInterval=90, dependencies=[
                dict(source='raw', target='kline', referenceLength=2)]),
            'SECOND': dict(analysisType='second', minInterval=0, dependencies=[
                dict(source='combined', target='FIRST', referenceLength=2)])}
        calls_cpu, calls_gpu = [], []
        def first(log):
            def generate(timestamp, dataRaw, dataAggregated, dataCombined):
                log.append(('first', timestamp, tuple(dataRaw['kline'])))
                rows = list(dataRaw['kline'].values())
                return {'VALUE': rows[-2][5] + rows[-1][5]}
            return generate
        def second(log):
            def generate(timestamp, dataRaw, dataAggregated, dataCombined):
                log.append(('second', timestamp, tuple(dataCombined['FIRST'])))
                rows = list(dataCombined['FIRST'].values())
                return {'VALUE': rows[-2]['VALUE'] + rows[-1]['VALUE']}
            return generate
        cpu = CombinedAnalysis(configuration, {0: {}}, {}, {
            'first': {'FN_GENERATE': first(calls_cpu)}, 'second': {'FN_GENERATE': second(calls_cpu)}})
        registry = StrategyRegistry()
        registry.register_combined(CombinedSpec('first', ('VALUE',), first(calls_gpu)))
        registry.register_combined(CombinedSpec('second', ('VALUE',), second(calls_gpu)))
        features = {'TEST': (FeatureSpec('second', 0, 'combined', 'VALUE', 'SECOND'),)}
        gpu = CombinedStreamingAnalysis({'TEST': PRECISIONS}, features,
            configuration={'TEST': configuration}, registry=registry, analysis_parameters={'TEST': {0: {}}})
        rows = marketRows(bars=19)['kline']
        expected = []
        for timestamp, row in rows.items():
            cpu.advanceBefore(timestamp+60)
            result = cpu.update(timestamp, timestamp+60, {'kline': {key: value for key, value in rows.items() if key<=timestamp}}, {0: {}})
            expected.append(result.get('combined_SECOND_VALUE'))
        actual, start = [], 0
        try:
            for stop in (2, 7, 11, 19):
                raw = {'TEST': {'kline': {stamp: row for stamp, row in rows.items() if start*60 <= stamp < stop*60}}}
                actual.append(gpu.prepare(raw).features[0, :, 0])
                start = stop
            tensor = torch.tensor([float('nan') if value is None else value for value in expected], dtype=torch.float64, device='cuda')
            torch.testing.assert_close(torch.cat(actual), tensor, rtol=0, atol=0, equal_nan=True)
            self.assertEqual(calls_gpu, calls_cpu)
        finally:
            gpu.clear()

    def test_combined_NNA_consumes_registered_GPU_results_with_its_minimum_interval(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import CombinedSpec, StrategyRegistry, FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        class Model:
            def getAnalysisScope(self): return 'combined'
            def getDevice(self): return 'cuda'
            def getMinInterval(self): return 90
            def getNKlines(self): return 2
            def getInputs(self):
                return [dict(source='combined', target='CUSTOM', field='VALUE', normalization='minmax')]
            def forward(self, inputData):
                return inputData[:, -1, :1] * .25 + .5
        registry = StrategyRegistry()
        registry.register_combined(CombinedSpec('custom', ('VALUE',),
            lambda timestamp, dataRaw, **kwargs: {'VALUE': next(reversed(dataRaw['kline'].values()))[5]}))
        configuration = {'TEST': {
            'CUSTOM': dict(analysisType='custom', minInterval=0, dependencies=[
                dict(source='raw', target='kline', referenceLength=1)]),
            'NNA_0': dict(analysisType='NNA', nnCode='saved')}}
        features = {'TEST': (FeatureSpec('score', 0, 'combined', 'NNA', 'NNA_0'),)}
        gpu = CombinedStreamingAnalysis({'TEST': PRECISIONS}, features,
            configuration=configuration, registry=registry, analysis_parameters={'TEST': {0: {}}}, models={'saved': Model()})
        rows = marketRows(bars=7)['kline']
        try:
            result = gpu.prepare({'TEST': {'kline': rows}})
            self.assertTrue(torch.isnan(result.features[0, 0, 0]).item())
            self.assertTrue(torch.isfinite(result.features[0, 1:, 0]).all().item())
            self.assertEqual(gpu.engines['TEST']._nodes['NNA_0']['minimum'], 90)
            self.assertGreaterEqual(len(gpu.engines['TEST'].results['CUSTOM']), 2)
        finally:
            gpu.clear()


class GPUStreamingNNARawClockTests(unittest.TestCase):
    def test_raw_windows_share_canonical_clock_and_match_one_bar_chunks_exactly(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from common import auxiliaries
        from research.core.simulation.gpu.streaming_nna import StreamingNNA
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        class Model:
            def getInputs(self):
                return [dict(source='raw', target='kline', field='CLOSEPRICE', normalization='minmax'),
                        dict(source='raw', target='metric', field='OPENINTEREST', normalization='maxabs')]
            def getNKlines(self): return 4
            def getDevice(self): return 'cuda'
            def forward(self, inputData):
                return inputData[:, -1, :1] * .125 + inputData[:, -1, 1:2] * .125 + .5
        features = {'TEST': (FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'saved'),), closed=False),)}
        raw = marketRows(bars=35, missing=True)
        key = ('saved', .5, 2)
        for precision in (32, 64):
            one = StreamingNNA({'TEST': PRECISIONS}, features, models={'saved': Model()}, precision=precision)
            many = StreamingNNA({'TEST': PRECISIONS}, features, models={'saved': Model()}, precision=precision)
            try:
                expected = []
                for index in range(35):
                    chunk = {'TEST': {name: {index*60: rows[index*60]} for name, rows in raw.items()}}
                    expected.append(one.prepare(chunk)['TEST'][key])
                actual, start = [], 0
                with mock.patch.object(auxiliaries, 'getNextIntervalTickTimestamp', wraps=auxiliaries.getNextIntervalTickTimestamp) as clock:
                    for stop in (1, 2, 6, 17, 35):
                        chunk = {'TEST': {name: {stamp: row for stamp, row in rows.items() if start*60<=stamp<stop*60}
                                          for name, rows in raw.items()}}
                        actual.append(many.prepare(chunk)['TEST'][key])
                        start = stop
                    # Only StreamingAnalysis's existing chunk-boundary validation
                    # reads the calendar; raw NNA window assembly needs no scans.
                    self.assertEqual(clock.call_count, 5)
                torch.testing.assert_close(torch.cat(actual), torch.cat(expected), rtol=0, atol=0, equal_nan=True)
            finally:
                one.clear()
                many.clear()


class GPUFormingPrefixBudgetTests(unittest.TestCase):
    def test_thirty_days_three_symbols_fit_the_single_output_allocation(self):
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        owner = object.__new__(StreamingAnalysis)
        owner.max_bytes = 512 * 1024 * 1024
        owner.symbols = ('FIRST', 'SECOND', 'THIRD')
        groups = tuple((start, min(43200, start+60), start*60, (start+60)*60)
                       for start in range(0, 43200, 60))
        sentinel = object()
        budget = owner.max_bytes // 8 // len(owner.symbols)
        # FP64: 38*8; FP32: 38*4; mixed FP16 IVP: 11*8+27*4.
        cases = ((64, dict.fromkeys(('kline', 'depth', 'aggTrade', 'metric'), 8), 304),
                 (32, dict.fromkeys(('kline', 'depth', 'aggTrade', 'metric'), 4), 152),
                 (16, {'kline': 8, 'depth': 4, 'aggTrade': 4, 'metric': 4}, 196))
        for precision, sizes, bytes_per_row in cases:
            with self.subTest(precision=precision, bytes_per_row=bytes_per_row):
                owner.precision = precision
                inputs = {name: types.SimpleNamespace(shape=(43200, width),
                          element_size=lambda size=sizes[name]: size)
                          for name, width in (('kline', 11), ('depth', 14), ('aggTrade', 8), ('metric', 5))}
                with mock.patch('research.core.simulation.gpu.streaming_aggregate.forming_tables', return_value=sentinel) as generate:
                    result = owner._forming_tables(groups, 0, inputs, {}, {})
                self.assertIs(result, sentinel)
                generate.assert_called_once_with(owner, groups, 0, inputs, {}, {}, arithmetic_dtype=None)
                self.assertLessEqual(43200 * bytes_per_row + len(groups) * 6 * 8, budget)
                if precision == 64:
                    self.assertGreater(43200 * bytes_per_row * 2, budget)
                capacity = owner._forming_capacity(inputs)
                self.assertEqual(capacity, (budget - 6 * 8) // bytes_per_row)
                self.assertGreater(capacity, 0)
                self.assertLessEqual(capacity * bytes_per_row + 6 * 8, budget)
                self.assertGreater((capacity + 1) * bytes_per_row + 6 * 8, budget)
                boundary = ((0, capacity, 0, capacity * 60),)
                oversized = ((0, capacity + 1, 0, (capacity + 1) * 60),)
                with mock.patch('research.core.simulation.gpu.streaming_aggregate.forming_tables', return_value=sentinel) as generate:
                    self.assertIs(owner._forming_tables(boundary, 0, inputs, {}, {}), sentinel)
                    with self.assertRaisesRegex(MemoryError,'Requested forming candle chunk exceeds memory budget; reduce gpuWorkload.chunkBars and rerun'):
                        owner._forming_tables(oversized, 0, inputs, {}, {})
                generate.assert_called_once_with(owner, boundary, 0, inputs, {}, {}, arithmetic_dtype=None)

    def test_bounded_tiles_match_full_prefixes_across_group_boundaries_and_carry(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.streaming_aggregate import forming_tables
        from test_gpu_analysis import PRECISIONS, cudaTables, marketRows
        from common import constants
        for precision in (32, 64):
            owner = object.__new__(StreamingAnalysis)
            owner.precision, owner.device = precision, 'cuda'
            inputs = cudaTables(marketRows(bars=18, missing=True), precision=precision)
            sources = {name: torch.zeros(18, dtype=torch.int64, device='cuda') for name in inputs}
            for value in sources.values():
                value[[0, 2, 8]] = constants.FORMATTEDDATATYPE_EMPTY
                value[5] = constants.FORMATTEDDATATYPE_DUMMY
            groups = [(0, 4, 0, 300), (4, 9, 300, 600), (9, 17, 600, 1080)]
            for prefix in (0, 1):
                expected = forming_tables(owner, groups, prefix, inputs, sources, PRECISIONS)
                pieces = {name: [] for name in inputs}
                for number, (start, stop, _, _) in enumerate(groups):
                    for begin in range(start, stop, 3):
                        end = min(stop, begin+3)
                        actual = forming_tables(owner, groups, prefix, inputs, sources, PRECISIONS,
                            row_start=begin, row_stop=end, group_number=number)
                        for name in actual:
                            self.assertLessEqual(len(actual[name]), 3)
                            torch.testing.assert_close(actual[name], expected[name][begin:end],
                                                       rtol=0, atol=0, equal_nan=True)
                            pieces[name].append(actual[name])
                for name in pieces:
                    torch.testing.assert_close(torch.cat(pieces[name]), expected[name],
                                               rtol=0, atol=0, equal_nan=True)



def _gpuSchedulingModules689():
    """Keep the historical producer and consumers together, without source edits."""
    package='research.core.simulation._gpu_scheduling_689a44d'
    if package not in sys.modules:
        parent=types.ModuleType(package)
        parent.__path__=[str(_PROJECT/'src/research/core/simulation/gpu')]
        sys.modules[package]=parent
        # Shared numeric kernels are unchanged by the scheduling comparison.
        # Historical scheduling helpers must use their own historical owner API.
        historical=('streaming_work','streaming_aggregate','streaming_preview',
                    'streaming','streaming_nna','streaming_combined')
        shared=('analysis','pipeline','plugins','runtime','strategy_registry',
                'parallel_analysis','market_input','ivp','nna')
        for name in shared:
            sys.modules[package+'.'+name]=importlib.import_module('research.core.simulation.gpu.'+name)
        try:
            for name in historical:
                source=subprocess.check_output(['git','--no-replace-objects','show',
                    '689a44d:src/research/core/simulation/gpu/'+name+'.py'],cwd=_PROJECT).decode('utf-8-sig')
                module=types.ModuleType(package+'.'+name)
                module.__file__=str(_PROJECT/'src/research/core/simulation/gpu'/(name+'.py'))
                module.__package__=package
                sys.modules[module.__name__]=module
                exec(compile(source,module.__file__,'exec'),module.__dict__)
        except BaseException:
            for name in (*historical,*shared):sys.modules.pop(package+'.'+name,None)
            sys.modules.pop(package,None)
            raise
    return {name:sys.modules[package+'.'+name] for name in ('streaming','streaming_nna','streaming_combined')}


def _gpuCombinedModule689():
    return _gpuSchedulingModules689()['streaming_combined']


def _combinedSchedulingCase(module, precision, *, mutate=False):
    import torch
    from research.core.simulation.gpu.strategy_registry import CombinedSpec, StrategyRegistry, FeatureSpec
    from test_gpu_analysis import PRECISIONS
    class Model:
        def getAnalysisScope(self): return 'combined'
        def getDevice(self): return 'cuda'
        def getMinInterval(self): return 90
        def getNKlines(self): return 3
        def getInputs(self):
            return [dict(source='combined', target='CUSTOM', field='VALUE', normalization='minmax'),
                    dict(source='raw', target='metric', field='OPENINTEREST', normalization='maxabs')]
        def forward(self, inputData):
            return torch.sigmoid(inputData.mean(dim=(1, 2)))[:, None]
    calls = []
    def generate(timestamp, dataRaw, dataAggregated, dataCombined):
        history = dataAggregated[1]['EMA_0']
        calls.append((timestamp, tuple(history), tuple(dataRaw['kline'])))
        latest = next(reversed(history.values()))
        if mutate:
            latest.values[0].add_(.125)
        value = latest['EMA']
        return {'VALUE': value, 'ZERO': value-value, 'COPY': value.clone()}
    registry = StrategyRegistry()
    registry.register_combined(CombinedSpec('custom', ('VALUE', 'ZERO', 'COPY'), generate))
    configuration = {'TEST': {
        'CUSTOM': dict(analysisType='custom', minInterval=90, dependencies=[
            dict(source='analysis', target='EMA_0', intervalID=1, referenceLength=2),
            dict(source='raw', target='kline', referenceLength=1)]),
        'NNA_0': dict(analysisType='NNA', nnCode='saved')}}
    features = {'TEST': (FeatureSpec('value', 0, 'combined', 'VALUE', 'CUSTOM'),
                         FeatureSpec('score', 0, 'combined', 'NNA', 'NNA_0'))}
    engine = module.CombinedStreamingAnalysis({'TEST': PRECISIONS}, features,
        configuration=configuration, registry=registry, models={'saved': Model()},
        analysis_parameters={'TEST': {0: {}, 1: {'EMA_0': {'nSamples': 3}}}}, precision=precision)
    return engine, calls


class GPUCombinedSchedulingOptimizationTests(unittest.TestCase):
    def test_cached_row_comparisons_are_exact_for_mutation_replacement_and_nonadjacent_rows(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming_combined import GPURow
        first = GPURow(('A', 'B'), torch.tensor([1., float('nan')], device='cuda'))
        same = GPURow(('A', 'B'), first.values.clone(), previous=first, equal=True)
        different = GPURow(('A', 'B'), torch.tensor([2., float('nan')], device='cuda'), previous=same, equal=False)
        restored = GPURow(('A', 'B'), first.values.clone(), previous=different, equal=False)
        with mock.patch.object(torch.Tensor, '__bool__', side_effect=AssertionError('Cached equality synchronized CUDA')):
            self.assertTrue(first == same)
            self.assertFalse(same == different)
        # Nonadjacent A->B->A must compare values, not a revision identifier.
        self.assertTrue(first == restored)
        same.values[0].add_(1)
        self.assertFalse(first == same)
        self.assertTrue(same == different)
        same.values = first.values.clone()
        self.assertTrue(first == same)
        first.values[0].add_(3)
        self.assertFalse(first == same)

    def test_inference_tensors_disable_version_cache_without_changing_equality(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu.streaming_combined import GPURow
        with torch.inference_mode():
            first = GPURow(('A',), torch.tensor([1.], device='cuda'))
            same = GPURow(('A',), first.values.clone(), previous=first, equal=True)
            self.assertIsNone(first._version)
            self.assertTrue(first == same)
            first.values.add_(1)
            self.assertFalse(first == same)

    def test_combined_inference_mode_matches_689a44d(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu import streaming_combined
        from test_gpu_analysis import marketRows
        prior = _gpuCombinedModule689()
        rows = {'TEST': marketRows(bars=35, missing=True)}
        engines = [_combinedSchedulingCase(module, 64) for module in (prior, streaming_combined)]
        try:
            with torch.inference_mode():
                outputs = [engine.prepare(rows).features for engine, _ in engines]
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0, equal_nan=True)
            self.assertEqual(engines[0][1], engines[1][1])
        finally:
            for engine, _ in engines:
                engine.clear()

    def test_higher_analysis_flags_and_deadlines_match_689a44d_across_chunks(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu import streaming_combined
        from test_gpu_analysis import marketRows
        prior = _gpuCombinedModule689()
        rows = marketRows(bars=89, missing=True)
        for precision in (32, 64):
            engines = [_combinedSchedulingCase(module, precision) for module in (prior, streaming_combined)]
            try:
                outputs = []
                for engine, calls in engines:
                    start, chunks = 0, []
                    for stop in (1, 2, 7, 34, 89):
                        chunk = {'TEST': {name: {stamp: row for stamp, row in table.items() if start*60<=stamp<stop*60}
                                          for name, table in rows.items()}}
                        chunks.append(engine.prepare(chunk).features)
                        start = stop
                    outputs.append(torch.cat(chunks, dim=1))
                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0, equal_nan=True)
                self.assertEqual(engines[0][1], engines[1][1])
            finally:
                for engine, _ in engines:
                    engine.clear()

    def test_callback_input_mutation_invalidates_batched_flags(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu import streaming_combined
        from test_gpu_analysis import marketRows
        prior = _gpuCombinedModule689()
        rows = {'TEST': marketRows(bars=43, missing=True)}
        engines = [_combinedSchedulingCase(module, 64, mutate=True) for module in (prior, streaming_combined)]
        try:
            outputs = [engine.prepare(rows).features for engine, _ in engines]
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0, equal_nan=True)
            self.assertEqual(engines[0][1], engines[1][1])
        finally:
            for engine, _ in engines:
                engine.clear()

    @unittest.skipUnless(os.environ.get('ATM_GPU_COMBINED_BENCHMARK') == 'confirm', 'Opt-in combined scheduling benchmark')
    def test_paired_combined_scheduling_against_689a44d(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from research.core.simulation.gpu import streaming_combined
        from test_gpu_analysis import marketRows
        prior = _gpuCombinedModule689()
        count = int(os.environ.get('ATM_GPU_COMBINED_BARS', '2048'))
        rounds = int(os.environ.get('ATM_GPU_COMBINED_ROUNDS', '3'))
        rows = {'TEST': marketRows(bars=count, missing=True)}
        for precision in (32, 64):
            times, peaks = {'689a44d': [], 'current': []}, {'689a44d': [], 'current': []}
            modules = (('689a44d', prior), ('current', streaming_combined))
            for trial in range(rounds+1):
                results, calls = {}, {}
                for name, module in (modules if trial % 2 else tuple(reversed(modules))):
                    engine, call_log = _combinedSchedulingCase(module, precision)
                    try:
                        torch.cuda.synchronize()
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        begin = time.perf_counter_ns()
                        result = engine.prepare(rows)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns()-begin)/1e6
                        results[name], calls[name] = result.features, call_log
                        if trial:
                            times[name].append(elapsed)
                            peaks[name].append(torch.cuda.max_memory_allocated()-baseline)
                    finally:
                        engine.clear()
                torch.testing.assert_close(results['689a44d'], results['current'], rtol=0, atol=0, equal_nan=True)
                self.assertEqual(calls['689a44d'], calls['current'])
            report = dict(revision='689a44d', precision=precision, bars=count, rounds=rounds,
                          exactOutputs=True, exactCallbacks=True, syntheticCallbacks=True)
            for name in times:
                report[name] = dict(median_ms=statistics.median(times[name]), samples_ms=times[name],
                                    peak_cuda_bytes=max(peaks[name]))
            report['speedup'] = report['689a44d']['median_ms']/report['current']['median_ms']
            print('GPU_COMBINED_PAIRED ' + json.dumps(report, sort_keys=True), flush=True)


class GPUStreamingNNAGroupedClockTests(unittest.TestCase):
    def test_higher_window_clock_uses_candle_groups(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        from common import auxiliaries, constants
        from research.core.simulation.gpu import streaming_nna
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        prior = _gpuSchedulingModules689()['streaming_nna']
        interval = constants.KLINE_INTERVAL_ID_3m
        class Model:
            def getInputs(self):
                return [dict(source='aggregated', target='kline', field='CLOSEPRICE', intervalID=interval, normalization='minmax')]
            def getNKlines(self): return 3
            def getDevice(self): return 'cuda'
            def forward(self, inputData): return inputData[:, -1, :1] * .25 + .5
        features = {'TEST': (FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'saved'),), closed=False),)}
        rows = marketRows(bars=95, missing=True)
        # An initial partial higher candle and splits inside its successors must
        # yield exactly the same forming windows as the per-minute baseline.
        rows = {name: {stamp+60: [row[0]+60, row[1]+60, *row[2:]] for stamp, row in table.items()}
                for name, table in rows.items()}
        timestamps = tuple(rows['kline'])
        openings = tuple(auxiliaries.getNextIntervalTickTimestamp(interval, stamp, nTicks=0) for stamp in timestamps)
        for precision in (32, 64):
            observed, calls = {}, {}
            for name, module in (('689a44d', prior), ('current', streaming_nna)):
                engine = module.StreamingNNA({'TEST': PRECISIONS}, features, models={'saved': Model()}, precision=precision)
                windows, scores, calls[name], start = [], [], [], 0
                original = module.infer_windows
                def capture(model, values):
                    windows.append(values.clone())
                    return original(model, values)
                try:
                    with mock.patch.object(module, 'infer_windows', side_effect=capture):
                        for stop in (1, 2, 7, 34, 95):
                            chunk = {'TEST': {target: {stamp: table[stamp] for stamp in timestamps[start:stop]}
                                              for target, table in rows.items()}}
                            with mock.patch.object(auxiliaries, 'getNextIntervalTickTimestamp', wraps=auxiliaries.getNextIntervalTickTimestamp) as clock:
                                scores.append(engine.prepare(chunk)['TEST'][('saved', .5, 2)])
                            groups = len(set(openings[start:stop]))
                            # Both paths use G+1 calendar calls for shared input
                            # aggregation and one raw validation. NNA adds 2*T
                            # calls in 689a44d, versus G+1 calls in the new path.
                            expected_calls = 2*(stop-start)+groups+2 if name == '689a44d' else 2*groups+3
                            self.assertEqual(clock.call_count, expected_calls, (name, start, stop, groups))
                            calls[name].append(clock.call_count)
                            start = stop
                    observed[name] = torch.cat(windows), torch.cat(scores)
                finally:
                    engine.clear()
            torch.testing.assert_close(observed['current'][0], observed['689a44d'][0], rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(observed['current'][1], observed['689a44d'][1], rtol=0, atol=0, equal_nan=True)
            self.assertLess(sum(calls['current']), sum(calls['689a44d']))


class GPUNNAIndependentBatchTests(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        self._comparison_stats = {}
        self._comparison_network = 'MLP'

    def tearDown(self):
        records = []
        for (network,kind),stats in self._comparison_stats.items():
            compared = stats['finite_count']
            records.append(dict(network=network,kind=kind,**stats,
                bit_equal_count=compared-stats['bit_mismatch_count'],
                bit_mismatch_percent=100*stats['bit_mismatch_count']/compared if compared else 0.,
                numeric_mismatch_percent=100*stats['numeric_mismatch_count']/compared if compared else 0.,
                missing_mismatch_percent=100*stats['missing_mismatch_count']/stats['total_count'] if stats['total_count'] else 0.))
        print('GPU_NNA_GROUPED_COMPARISON '+json.dumps(dict(test=self._testMethodName,comparisons=records),sort_keys=True),flush=True)

    def _record_comparison(self, kind, actual, expected, *, rtol, atol):
        import torch
        left,right = actual.reshape(-1).contiguous(),expected.reshape(-1).contiguous()
        finite = torch.isfinite(left)&torch.isfinite(right)
        bits = torch.int64 if left.dtype==torch.float64 else torch.int32
        mismatch = (left!=right)&finite
        bit_mismatch = (left.view(bits)!=right.view(bits))&finite
        permitted = mismatch&torch.isclose(left,right,rtol=rtol,atol=atol)
        counts = torch.stack((finite.sum(),mismatch.sum(),bit_mismatch.sum(),
            (torch.isnan(left)!=torch.isnan(right)).sum(),permitted.sum())).cpu().tolist()
        delta = torch.where(finite,(left-right).abs(),0).amax().item() if left.numel() else 0.
        stats = self._comparison_stats.setdefault((self._comparison_network,kind),dict(total_count=0,finite_count=0,
            numeric_mismatch_count=0,bit_mismatch_count=0,missing_mismatch_count=0,permitted_difference_count=0,
            maximum_absolute_difference=0.,rtol=rtol,atol=atol))
        stats['total_count'] += left.numel()
        for name,count in zip(('finite_count','numeric_mismatch_count','bit_mismatch_count',
                               'missing_mismatch_count','permitted_difference_count'),counts):
            stats[name] += count
        stats['maximum_absolute_difference'] = max(stats['maximum_absolute_difference'],delta)

    @staticmethod
    def _model(network, *, combined=False, seed=781):
        import torch
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        inputs = [dict(source='raw',target='kline',field='CLOSEPRICE',normalization='maxabs')]
        if combined:
            inputs.append(dict(source='combined',target='CUSTOM',field='VALUE',normalization='minmax'))
        else:
            from common import constants
            inputs.append(dict(source='aggregated',target='kline',field='CLOSEPRICE',
                intervalID=constants.KLINE_INTERVAL_ID_3m,normalization='minmax'))
        metadata = dict(formatVersion=2,neuralNetworkType=network,analysisScope='combined' if combined else 'interval',
            nKlines=3,hiddenSize=5,inputs=inputs,device='cpu')
        if combined:
            metadata['minInterval'] = 90
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            metadata['stateDict'] = createModel(metadata).state_dict()
        return create_research_inference_model(metadata,device='cuda',precision=32)

    @staticmethod
    def _raw():
        from test_gpu_analysis import marketRows
        rows = {}
        for number,symbol in enumerate(('FIRST','SECOND','THIRD')):
            rows[symbol] = marketRows(bars=17,missing=True)
            for stamp,row in rows[symbol]['kline'].items():
                for column in (2,3,4,5):
                    if row[column] is not None:
                        row[column] += number*(1+stamp/600)
        return rows

    @staticmethod
    def _chunk(raw, start, stop):
        return {symbol:{name:{stamp:row for stamp,row in table.items() if start*60<=stamp<stop*60}
                        for name,table in tables.items()} for symbol,tables in raw.items()}

    def _same_scores(self, actual, expected):
        import torch
        # Network batch shape can move the FP32 prediction across one final
        # five-decimal score rounding boundary; missing locations remain exact.
        self._record_comparison('scores',actual,expected,rtol=0,atol=1e-5)
        self.assertTrue(torch.equal(torch.isnan(actual),torch.isnan(expected)))
        torch.testing.assert_close(actual,expected,rtol=0,atol=1e-5,equal_nan=True)

    @staticmethod
    def _forward_observer(model, outputs):
        original = model.forward
        def forward(inputData):
            result = original(inputData=inputData)
            outputs.append(result)
            return result
        return forward

    def _same_predictions(self, actual, expected):
        import torch
        self._record_comparison('predictions',actual,expected,rtol=1e-6,atol=1e-6)
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)

    def test_interval_batches_pool_symbols_keep_other_models_and_histories_isolated(self):
        import torch
        from test_gpu_analysis import PRECISIONS
        from research.core.simulation.gpu.streaming_nna import StreamingNNA
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        raw = self._raw()
        for network in ('MLP','CNN','RNN'):
            with self.subTest(network=network):
                shared,other = self._model(network),self._model(network,seed=782)
                self._comparison_network = network
                features = {symbol:(FeatureSpec('score',0,'indicator','NNA','NNA',
                    (('nnCode','other' if symbol=='THIRD' else 'shared'),),closed=False),) for symbol in raw}
                models = dict(shared=shared,other=other)
                many = StreamingNNA({symbol:PRECISIONS for symbol in raw},features,models=models)
                singles = {symbol:StreamingNNA({symbol:PRECISIONS},{symbol:features[symbol]},models=models) for symbol in raw}
                try:
                    for start,stop in ((0,2),(2,11),(11,17)):
                        chunk = self._chunk(raw,start,stop)
                        batched_predictions = {id(model):[] for model in (shared,other)}
                        reference_predictions = {id(model):[] for model in (shared,other)}
                        with mock.patch.object(shared,'forward',side_effect=self._forward_observer(shared,batched_predictions[id(shared)])) as shared_calls, \
                             mock.patch.object(other,'forward',side_effect=self._forward_observer(other,batched_predictions[id(other)])) as other_calls:
                            actual = many.prepare(chunk)
                        self.assertEqual([call.kwargs['inputData'].shape[0] for call in shared_calls.call_args_list],[2*(stop-start)])
                        self.assertEqual([call.kwargs['inputData'].shape[0] for call in other_calls.call_args_list],[stop-start])
                        for symbol,single in singles.items():
                            model = other if symbol=='THIRD' else shared
                            with mock.patch.object(model,'forward',side_effect=self._forward_observer(model,reference_predictions[id(model)])):
                                expected = single.prepare({symbol:chunk[symbol]})[symbol]
                            for key,value in actual[symbol].items():
                                self._same_scores(value,expected[key])
                            for key,history in single.history.items():
                                for column,(openings,values) in history.items():
                                    observed = many.history[key][column]
                                    self.assertEqual(observed[0],openings)
                                    torch.testing.assert_close(observed[1],values,rtol=0,atol=0,equal_nan=True)
                        for model in (shared,other):
                            self._same_predictions(torch.cat(batched_predictions[id(model)]),torch.cat(reference_predictions[id(model)]))
                finally:
                    many.clear()
                    for single in singles.values(): single.clear()

    def test_combined_batches_preserve_minimum_interval_and_retained_scheduler_values(self):
        import torch
        from test_gpu_analysis import PRECISIONS
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec,CombinedSpec,StrategyRegistry
        raw = self._raw()
        registry = StrategyRegistry()
        registry.register_combined(CombinedSpec('custom',('VALUE',),
            lambda timestamp,dataRaw,**kwargs:{'VALUE':next(reversed(dataRaw['kline'].values()))[5]}))
        for network in ('MLP','CNN','RNN'):
            with self.subTest(network=network):
                shared,other = self._model(network,combined=True),self._model(network,combined=True,seed=782)
                self._comparison_network = network
                models = dict(shared=shared,other=other)
                configuration = {symbol:{'CUSTOM':dict(analysisType='custom',minInterval=0,dependencies=[
                    dict(source='raw',target='kline',referenceLength=1)]),
                    'NNA_0':dict(analysisType='NNA',nnCode='other' if symbol=='THIRD' else 'shared')} for symbol in raw}
                features = {symbol:(FeatureSpec('score',0,'combined','NNA','NNA_0'),) for symbol in raw}
                def engine(symbols):
                    return CombinedStreamingAnalysis({symbol:PRECISIONS for symbol in symbols},
                        {symbol:features[symbol] for symbol in symbols},configuration={symbol:configuration[symbol] for symbol in symbols},
                        registry=registry,models=models,analysis_parameters={symbol:{0:{}} for symbol in symbols})
                many,singles = engine(tuple(raw)),{symbol:engine((symbol,)) for symbol in raw}
                try:
                    for start,stop in ((0,7),(7,17)):
                        chunk = self._chunk(raw,start,stop)
                        batched_predictions = {id(model):[] for model in (shared,other)}
                        reference_predictions = {id(model):[] for model in (shared,other)}
                        with mock.patch.object(shared,'forward',side_effect=self._forward_observer(shared,batched_predictions[id(shared)])) as shared_calls, \
                             mock.patch.object(other,'forward',side_effect=self._forward_observer(other,batched_predictions[id(other)])) as other_calls:
                            actual = many.prepare(chunk)
                        self.assertEqual(shared_calls.call_count,1)
                        self.assertEqual(other_calls.call_count,1)
                        self.assertGreater(shared_calls.call_args.kwargs['inputData'].shape[0],
                                           other_calls.call_args.kwargs['inputData'].shape[0])
                        for index,symbol in enumerate(actual.symbols):
                            single = singles[symbol]
                            model = other if symbol=='THIRD' else shared
                            with mock.patch.object(model,'forward',side_effect=self._forward_observer(model,reference_predictions[id(model)])):
                                expected = single.prepare({symbol:chunk[symbol]})
                            self._same_scores(actual.features[index],expected.features[0])
                            node,reference = many.engines[symbol]._nodes['NNA_0'],single.engines[symbol]._nodes['NNA_0']
                            self.assertEqual(node['minimum'],90)
                            self.assertEqual(node['last'],reference['last'])
                            self.assertEqual(tuple(many.engines[symbol].results['NNA_0']),tuple(single.engines[symbol].results['NNA_0']))
                            for key,value in many.engines[symbol]._linearized.items():
                                reference = single.engines[symbol]._linearized[key]
                                self.assertEqual(value is None,reference is None)
                                if value is not None:
                                    if key.endswith('_NNA'):
                                        self._same_scores(value,reference)
                                    else:
                                        torch.testing.assert_close(value,reference,rtol=0,atol=0,equal_nan=True)
                        for model in (shared,other):
                            self._same_predictions(torch.cat(batched_predictions[id(model)]),torch.cat(reference_predictions[id(model)]))
                finally:
                    many.clear()
                    for single in singles.values(): single.clear()

    def test_full_history_predictions_pool_symbols_and_share_alpha_beta_only_requests(self):
        import torch
        from test_gpu_analysis import PRECISIONS
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.nna import precompute_market_nna_predictions,precompute_market_nna_predictions_many
        raw = self._raw()
        shared,other = self._model('MLP'),self._model('MLP',seed=782)
        features = (FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','shared'),),closed=False),)
        context = prepare_market(raw,{symbol:PRECISIONS for symbol in raw},features,models=dict(shared=shared,other=other))
        requests = [('FIRST',dict(nnCode='shared',alpha=.5,beta=2)),('SECOND',dict(nnCode='shared')),
                    ('THIRD',dict(nnCode='other')),('FIRST',dict(nnCode='shared',alpha=.8,beta=4))]
        try:
            with mock.patch.object(shared,'forward',wraps=shared.forward) as shared_calls, \
                 mock.patch.object(other,'forward',wraps=other.forward) as other_calls:
                actual = precompute_market_nna_predictions_many(context,requests)
            self.assertEqual([call.kwargs['inputData'].shape[0] for call in shared_calls.call_args_list],[34])
            self.assertEqual([call.kwargs['inputData'].shape[0] for call in other_calls.call_args_list],[17])
            self.assertIs(actual[0],actual[3])
            for result,(symbol,params) in zip(actual,requests):
                expected = precompute_market_nna_predictions(context,symbol,params)
                self.assertTrue(torch.equal(result[1],expected[1]))
                self._same_predictions(result[0],expected[0])
        finally:
            context.clear()


class GPUStreamingOutputOwnershipTests(unittest.TestCase):
    def _cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        return torch

    def test_final_symbol_slices_match_independent_histories_and_release_sources(self):
        import weakref
        torch = self._cuda()
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        class Model:
            def getInputs(self):
                return [dict(source='raw', target='kline', field='CLOSEPRICE', normalization='minmax')]
            def getNKlines(self): return 4
            def getDevice(self): return 'cuda'
            def forward(self, inputData): return inputData[:, -1, :1] * .25 + .5
        specs = (FeatureSpec('close',0,'kline',5,closed=False),
                 FeatureSpec('sma',0,'indicator','SMA','SMA',(('nSamples',3),)),
                 FeatureSpec('forming',1,'indicator','EMA','EMA',(('nSamples',3),),closed=False),
                 FeatureSpec('closed',1,'closed',0),
                 FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','saved'),),closed=False))
        symbols = tuple('TEST'+str(index) for index in range(5))
        rows = marketRows(bars=39,missing=True)
        raw = {symbol:copy.deepcopy(rows) for symbol in symbols}
        for index,symbol in enumerate(symbols):
            for row in raw[symbol]['kline'].values():
                if row[5] is not None:
                    row[5] += index * .01
        def chunk(start,stop):
            return {symbol:{name:{stamp:row for stamp,row in table.items() if start*60<=stamp<stop*60}
                            for name,table in raw[symbol].items()} for symbol in symbols}
        cases = [(precision,engine_precision) for precision in (16,32) for engine_precision in (None,64,32)] + [(64,None)]
        for precision,engine_precision in cases:
            with self.subTest(precision=precision,engine_precision=engine_precision):
                engine_options = {} if engine_precision is None else dict(engine_precision=engine_precision)
                many = StreamingAnalysis({symbol:PRECISIONS for symbol in symbols},
                    {symbol:specs for symbol in symbols},precision=precision,include_depth=True,models={'saved':Model()},**engine_options)
                singles = [StreamingAnalysis({symbol:PRECISIONS},{symbol:specs},precision=precision,
                    include_depth=True,models={'saved':Model()},**engine_options) for symbol in symbols]
                resolved_analysis = 64 if precision==64 else 32
                resolved_engine = resolved_analysis if engine_precision is None else engine_precision
                self.assertEqual(many.precision,resolved_analysis)
                self.assertEqual(many.engine_precision,engine_precision)
                self.assertEqual(many.price_dtype,torch.float64 if resolved_engine==64 else torch.float32)
                sources,host = [],[]
                original_prepare,original_transfer = many._prepare_symbol,many._transfer_market
                def observe(*args):
                    self.assertTrue(all(reference() is None for reference in sources))
                    self.assertTrue(all(reference() is None for reference in host))
                    output = original_prepare(*args)
                    sources[:] = [weakref.ref(value) for value in output if value is not None]
                    return output
                def transfer(packed):
                    host[:] = [weakref.ref(value) for table in packed for value in table.values()]
                    return original_transfer(packed)
                start = 0
                retained = []
                try:
                    with mock.patch.object(many,'_prepare_symbol',new=observe), \
                         mock.patch.object(many,'_transfer_market',new=transfer):
                        for stop in (1,8,21,39):
                            current = chunk(start,stop)
                            actual = many.prepare(current)
                            expected = [engine.prepare({symbol:current[symbol]}) for symbol,engine in zip(symbols,singles)]
                            for name in ('prices','features','depth'):
                                values = getattr(actual,name)
                                self.assertTrue(values.is_contiguous())
                                selected_precision = resolved_engine if name in ('prices','depth') else resolved_analysis
                                self.assertEqual(values.dtype,torch.float64 if selected_precision==64 else torch.float32)
                                torch.testing.assert_close(values,torch.cat([getattr(value,name) for value in expected]),
                                    rtol=0,atol=0,equal_nan=True)
                            # A previous PreparedAnalysis remains independent;
                            # the next prepare must never overwrite its storage.
                            retained.append((actual,actual.features.clone()))
                            for previous,snapshot in retained:
                                torch.testing.assert_close(previous.features,snapshot,rtol=0,atol=0,equal_nan=True)
                            start = stop
                    self.assertTrue(all(reference() is None for reference in sources+host))
                finally:
                    many.clear()
                    for engine in singles:
                        engine.clear()

    def test_later_symbol_failure_joins_writers_before_releasing_final_arrays(self):
        torch = self._cuda()
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        symbols = ('FIRST','SECOND','THIRD')
        features = {symbol:(FeatureSpec('close',0,'kline',5,closed=False),) for symbol in symbols}
        engine = StreamingAnalysis({symbol:PRECISIONS for symbol in symbols},features,precision=64)
        original = engine._prepare_symbol
        def fail_later(symbol,*args):
            result = original(symbol,*args)
            if symbol == 'THIRD':
                raise RuntimeError('Observed late-symbol failure')
            return result
        try:
            with mock.patch.object(engine,'_prepare_symbol',side_effect=fail_later):
                with self.assertRaisesRegex(RuntimeError,'Observed late-symbol failure'):
                    engine.prepare({symbol:marketRows(bars=17) for symbol in symbols})
            self.assertIsNone(engine.last_timestamp)
            self.assertTrue(all(stream.query() for stream in engine._streams.values()))
        finally:
            engine.clear()

    def test_mismatched_feature_widths_fail_before_processing_without_broadcast(self):
        self._cuda()
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS,marketRows
        close = FeatureSpec('close',0,'kline',5,closed=False)
        engine = StreamingAnalysis({'FIRST':PRECISIONS,'SECOND':PRECISIONS},
            {'FIRST':(close,FeatureSpec('closed',0,'closed',0)),'SECOND':(close,)},precision=64)
        try:
            with mock.patch.object(engine,'_prepare_symbol',wraps=engine._prepare_symbol) as prepare:
                with self.assertRaisesRegex(ValueError,'identical feature widths'):
                    engine.prepare({'FIRST':marketRows(bars=3),'SECOND':marketRows(bars=3)})
                self.assertEqual(prepare.call_count,0)
            self.assertIsNone(engine.first_timestamp)
            self.assertIsNone(engine.last_timestamp)
        finally:
            engine.clear()

    def test_overlap_releases_unobserved_preparation_without_mutating_observers(self):
        import weakref
        torch = self._cuda()
        from research.core.simulation.simulation import Simulation
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.market_input import array_payload,build_dense_raw
        from test_gpu_analysis import marketRows
        original_prepare,original_evaluate = StreamingAnalysis.prepare,GPUSimulator.evaluate
        for observed in (False,True):
            with self.subTest(retained_observer=observed):
                params = _configuration(ticks=32,slippage=True)
                params.update(device='GPU',precision=64,partialLimitFills=True)
                params['tradeConfigurations']['PASSIVE'].update(strategyType='example_momentum',
                    strategyParams={'threshold':.0001,'quantity':.001})
                simulation = Simulation(str(_PROJECT),0,_MemoryIPC({}),creationTime=_BEGIN,**params)
                simulation.start()
                self.assertEqual(simulation.getStatus(),'PROCESSING',simulation._Simulation__errorMsg)
                references,held,original_sizes = [],[],[]
                evaluations = []
                def prepare(owner,raw):
                    result = original_prepare(owner,raw)
                    references[:] = [weakref.ref(result),weakref.ref(result.prices),weakref.ref(result.features)]
                    if observed:
                        held.append(result)
                        original_sizes.append((result.prices.shape,result.features.shape,result.features.clone()))
                    return result
                def evaluate(owner,*args,**kwargs):
                    if not observed:
                        self.assertIsNone(references[0]())
                        if evaluations:
                            self.assertIsNone(references[1]())
                            self.assertIsNone(references[2]())
                    result = original_evaluate(owner,*args,**kwargs)
                    evaluations.append(result.stats.clone())
                    return result
                rows = marketRows(bars=32)
                try:
                    with mock.patch.object(StreamingAnalysis,'prepare',new=prepare), \
                         mock.patch.object(GPUSimulator,'evaluate',new=evaluate):
                        for start,stop in ((0,16),(16,32)):
                            begin,end = _BEGIN+start*60,_BEGIN+stop*60-1
                            payload = {name:[array_payload(([row[0]+_BEGIN,row[1]+_BEGIN,*row[2:]]
                                for stamp,row in table.items() if start*60<=stamp<stop*60),name)] for name,table in rows.items()}
                            dense = build_dense_raw({_SYMBOL:{'GR':(_BEGIN,_BEGIN+32*60-1)}},begin,end,{_SYMBOL:payload})
                            simulation._Simulation__buildGPUReplay(dense,final=stop==32)
                            self.assertEqual(simulation._Simulation__gpuReplay['overlap'],0 if start==0 else 1)
                            simulation._Simulation__gpuReplay = None
                    self.assertEqual(len(evaluations),2)
                    for result,(price_shape,feature_shape,snapshot) in zip(held,original_sizes):
                        self.assertEqual(result.prices.shape,price_shape)
                        self.assertEqual(result.features.shape,feature_shape)
                        torch.testing.assert_close(result.features,snapshot,rtol=0,atol=0,equal_nan=True)
                finally:
                    simulation._Simulation__releaseGPUInputs()
