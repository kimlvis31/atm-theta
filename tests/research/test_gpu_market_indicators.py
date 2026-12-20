"""Opt-in, read-only real-market FP64 comparison of all 17 CUDA indicators.

ATM_MARKET_INDICATORS=confirm enables this test. Optional settings:
  ATM_MARKET_INDICATORS_SYMBOL=BTCUSDT
  ATM_MARKET_INDICATORS_START=2024-07-01 (UTC ISO time or minute epoch)
  ATM_MARKET_INDICATORS_BARS=86401 (default: 60 days plus one minute)
  ATM_MARKET_INDICATORS_SPLITS=whole,monthly,boundaries
  ATM_MARKET_INDICATORS_MEMORY_MIB=256
  ATM_MARKET_INDICATORS_IVP_MAX_BINS=4096
  ATM_MARKET_INDICATORS_CPU=confirm (additional original CPU generate comparison)
DB connection settings follow gpu_portfolio_data.connect / ATM_COLLECTION_PORT.

NULLs, missing rows, dummy sources, prices and parameters are never repaired.
NNA uses the existing deterministic ProfileModel, not a saved trading model;
its established FP32 inference is returned through the FP64 analysis interface.
Only SELECT/SHOW queries and stdout measurements are used. No files are written.
"""
from contextlib import closing
from datetime import datetime, timezone
import ctypes
import copy
import hashlib
import importlib
import json
import os
import re
import threading
import time
import unittest

import numpy as np
import psutil
import torch

from gpu_portfolio_data import connect
from test_gpu_indicator_profile import ProfileModel, settings
from common import constants
from common.market_data import reader
from research.core.market_data.market import formatMarketRowsArrays
from research.core.simulation.gpu.analysis import _PACKAGES
from research.core.simulation.gpu.ivp import StreamingIVP
from research.core.simulation.gpu.market_input import DenseMarketTable, WIDTHS
from research.core.simulation.gpu.plugins import get_plugin
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import StreamingAnalysis


MONTH = 30 * 1440


def emit(event, **values):
    print(json.dumps(dict(event = event, **values), allow_nan = False, sort_keys = True), flush = True)


def configuration():
    symbol = os.environ.get('ATM_MARKET_INDICATORS_SYMBOL', 'BTCUSDT')
    if not re.fullmatch(r'[A-Z0-9_]{1,32}', symbol):
        raise ValueError('Specify one exact descriptor symbol')
    value = os.environ.get('ATM_MARKET_INDICATORS_START', os.environ.get('ATM_PORTFOLIO_START', '2024-07-01'))
    if value.isdecimal():
        start = int(value)
    else:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        parsed = parsed.replace(tzinfo = timezone.utc) if parsed.tzinfo is None else parsed
        if parsed.microsecond:
            raise ValueError('Market indicator start must be an exact minute')
        start = int(parsed.timestamp())
    bars = int(os.environ.get('ATM_MARKET_INDICATORS_BARS', str(2 * MONTH + 1)))
    budget = int(os.environ.get('ATM_MARKET_INDICATORS_MEMORY_MIB', '256')) * 1024 * 1024
    patterns = tuple(os.environ.get('ATM_MARKET_INDICATORS_SPLITS', 'whole,monthly,boundaries').split(','))
    max_bins = int(os.environ.get('ATM_MARKET_INDICATORS_IVP_MAX_BINS', '4096'))
    if start < 0 or start % 60 or not 2 <= bars <= 3 * MONTH + 1:
        raise ValueError('Requires a canonical minute start and 2..129601 bars')
    if not 64 * 1024 * 1024 <= budget <= 1024 * 1024 * 1024 or not 1 <= max_bins <= 4096:
        raise ValueError('Requires 64..1024 MiB and an IVP bin guard of 1..4096')
    if len(patterns) < 2 or len(set(patterns)) != len(patterns) or set(patterns) - {'whole', 'monthly', 'boundaries'}:
        raise ValueError('Select at least two distinct whole/monthly/boundaries partition patterns')
    return symbol, start, bars, budget, patterns, max_bins


class MemorySample:
    """Sample absolute RSS during both CUDA work and CPU validation."""
    def __enter__(self):
        self.process = psutil.Process()
        self.initial = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target = self.sample, daemon = True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.wait(.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def load_market(symbol, start, bars):
    """Fetch once in bounded windows; every replay receives these same arrays.

    The portfolio helper's connection is reused, but its OHLC-completeness gate
    and three-symbol/31-day restriction deliberately do not filter this fixture.
    """
    timestamps = start + np.arange(bars, dtype = np.int64) * 60
    values = {target: np.empty((bars, width), dtype = np.float64) for target, width in WIDTHS.items()}
    fetched = dict.fromkeys(WIDTHS, 0)
    begin_time = time.perf_counter()
    with MemorySample() as memory, closing(connect()) as connection, connection.cursor() as cursor:
        cursor.execute('SHOW transaction_read_only')
        if cursor.fetchone()[0] != 'on':
            raise RuntimeError('Real-market indicator comparison requires a read-only connection')
        cursor.execute('SELECT precisions FROM descriptors WHERE symbol=%s', (symbol,))
        descriptor = cursor.fetchone()
        if descriptor is None:
            raise ValueError('Requested symbol has no existing database descriptor: ' + symbol)
        precisions = descriptor[0]
        if not isinstance(precisions, dict):
            raise ValueError('Descriptor precisions must be a mapping')
        for begin in range(0, bars, MONTH):
            end = min(begin + MONTH, bars)
            span = (int(timestamps[begin]), int(timestamps[end - 1]))
            for target in WIDTHS:
                cursor.execute(reader.PGQUERY_READFROMDB[target], (symbol, *span))
                records = cursor.fetchall()
                fetched[target] += len(records)
                payload = formatMarketRowsArrays(records, target, span)
                if not np.array_equal(payload['timestamps'], timestamps[begin:end]):
                    raise ValueError('Formatted market rows changed their requested minute grid')
                values[target][begin:end] = payload['values']
                del records, payload
    keys = tuple(map(int, timestamps))
    raw = {target: DenseMarketTable(keys, matrix, timestamps) for target, matrix in values.items()}
    digest = hashlib.sha256()
    for target, matrix in values.items():
        sources, counts = np.unique(matrix[:, -1], return_counts = True)
        missing = np.isnan(matrix[:, 2:-2]).sum(axis = 0)
        digest.update(target.encode())
        digest.update(matrix.tobytes())
        emit('MARKET_INDICATOR_INPUT', symbol = symbol, target = target, bars = bars,
             database_rows = fetched[target], nan_by_column = missing.tolist(),
             source_rows = {str(source): int(count) for source, count in zip(sources, counts)},
             infinite_values = int(np.isinf(matrix).sum()))
        matrix.flags.writeable = False
    timestamps.flags.writeable = False
    emit('MARKET_INDICATOR_LOAD', symbol = symbol, start = start, end = int(timestamps[-1]), bars = bars,
         seconds = time.perf_counter() - begin_time, ram_peak_bytes = memory.peak,
         input_sha256 = digest.hexdigest(), read_only = True)
    return precisions, raw


def partitions(pattern, bars):
    if pattern == 'whole':
        return (bars,)
    if pattern == 'monthly':
        return tuple(range(MONTH, bars, MONTH)) + (bars,)
    # Both sides of every 30-day boundary, plus warmup/small-kernel boundaries.
    stops = {1, 2, 15, 16, 17, 127, 128, 129, 1439, 1440, 1441, bars}
    for edge in range(MONTH, bars + 1, MONTH):
        stops.update((edge - 1, edge, edge + 1))
    return tuple(sorted(stop for stop in stops if 0 < stop <= bars))


def preflight_ivp(raw, precisions, params, budget, max_bins):
    """Use the actual CUDA metadata kernel before allocating any IVP profiles."""
    begin = time.perf_counter()
    candles = torch.as_tensor(raw['kline'].rows[:, :11].copy(), dtype = torch.float64, device = 'cuda')
    engine = StreamingIVP(params, precisions, precision = 64, device = 'cuda', max_bytes = budget)
    bars, stride = candles.shape
    metadata = candles.new_empty((bars, 3))
    engine._metadata(1, 1, (candles, metadata, engine.metadata_state.clone(),
        *(ctypes.c_int(value) for value in (bars, stride, engine.samples, engine.digits)), ctypes.c_double(engine.gamma)))
    bins = metadata[:, 1].cpu().numpy()
    if not np.isfinite(bins).all():
        raise ValueError('Actual market IVP metadata contains nonfinite bin counts; no profiles allocated')
    largest = float(np.max(bins))
    fixed_bytes = bars * (stride * 16 + 13 * 8) + 64
    estimate = fixed_bytes + max(0, largest) * 45 + 16
    emit('MARKET_INDICATOR_IVP_GUARD', max_bins = largest, max_allowed_bins = max_bins,
         estimated_bytes = estimate, budget_bytes = budget, seconds = time.perf_counter() - begin)
    if not np.isfinite(bins).all() or np.any(bins < 0):
        raise ValueError('Actual market IVP metadata is invalid; prices/parameters were not altered')
    if largest > max_bins or estimate > budget:
        raise MemoryError('Actual market IVP profile exceeds the explicit bin/memory guard; select another window')
    del candles, metadata, engine


def slice_market(raw, begin, end):
    return {target: DenseMarketTable(table.timestamps[begin:end], table.rows[begin:end],
                                     table.timestamp_array[begin:end]) for target, table in raw.items()}


class CPUProfileModel:
    """Same profile weights and input metadata; only inference device differs."""
    def __init__(self, gpu):
        self.model = copy.deepcopy(gpu.model).cpu().eval()
        self.inputs, self.window = gpu.getInputs(), gpu.getNKlines()

    def getInputs(self): return self.inputs
    def getNKlines(self): return self.window
    def getDevice(self): return 'cpu'

    def forward(self, inputData):
        with torch.no_grad():
            tensor = inputData.unsqueeze(0) if inputData.ndim == 2 else inputData
            return self.model(tensor.float())


def cpu_fields(code, module, record, fields):
    """Use the same CPU output conversion as test_gpu_analysis.py."""
    values = []
    for field in fields:
        if field in ('BOLLOW', 'BOLHIGH'):
            band = record['BOL']
            value = None if band is None else band[0 if field == 'BOLLOW' else 1]
        elif code == 'SWING':
            value = module.linearize(0, 'SWING', record)['0_SWING_' + field]
        elif code == 'IVP':
            value = record['volumePriceLevelProfile_NearBoundaries'][int(field[2:])]
        else:
            value = record[field]
        values.append(float('nan') if value is None else value)
    return np.asarray(values, dtype = np.float64)


@unittest.skipUnless(os.environ.get('ATM_MARKET_INDICATORS') == 'confirm' and torch.cuda.is_available(),
                     'Opt-in read-only real-market CUDA indicator comparison')
class MarketIndicatorTests(unittest.TestCase):
    def test_all_seventeen_fp64_indicators_match_across_long_market_partitions(self):
        symbol, start, bars, budget, patterns, max_bins = configuration()
        cases = settings()
        self.assertEqual(len(cases), 17)
        missing = sorted(set(cases) - (set(_PACKAGES) | {'NNA'}))
        if missing:
            self.skipTest('All 17 local indicator modules are required: missing ' + ', '.join(missing))
        unavailable = [code for code in cases if not (get_plugin(code).PATH / 'analysis.cu').is_file()]
        if unavailable:
            self.skipTest('Local CUDA sources required for all 17 modules: ' + ', '.join(unavailable))
        fields = [(code, field) for code in cases for field in (('NNA',) if code == 'NNA' else _PACKAGES[code][1])]
        specs = tuple(FeatureSpec(code + ':' + field, constants.KLINTERVAL, 'indicator', field, code,
                                  tuple(cases[code].items()), closed = code != 'NNA') for code, field in fields)
        precisions, raw = load_market(symbol, start, bars)
        preflight_ivp(raw, precisions, cases['IVP'], budget, max_bins)
        model = ProfileModel()
        reference = np.empty((bars, len(fields)), dtype = np.float64)
        reference_counts = None
        for iteration, pattern in enumerate(patterns):
            stream = StreamingAnalysis({symbol: precisions}, {symbol: specs}, precision = 64,
                                       max_bytes = budget, models = {'profile': model})
            stops = partitions(pattern, bars)
            finite = np.zeros(len(fields), dtype = np.int64)
            missing_values = finite.copy()
            infinite = finite.copy()
            valid_modules = dict.fromkeys(cases, 0)
            indices = {code: [index for index, pair in enumerate(fields) if pair[0] == code] for code in cases}
            digest = hashlib.sha256()
            elapsed, begin = 0., 0
            torch.cuda.synchronize()
            used = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            wall = time.perf_counter()
            try:
                with MemorySample() as memory:
                    for end in stops:
                        chunk = slice_market(raw, begin, end)
                        tick = time.perf_counter()
                        result = stream.prepare({symbol: chunk})
                        torch.cuda.synchronize()
                        elapsed += time.perf_counter() - tick
                        self.assertEqual(result.features.dtype, torch.float64)
                        self.assertEqual(result.features.shape, (1, end - begin, len(fields)))
                        self.assertEqual(result.timestamps, raw['kline'].timestamps[begin:end])
                        np.testing.assert_array_equal(result.prices[0].cpu().numpy(), raw['kline'].rows[begin:end, 2:6])
                        current = result.features[0].cpu().numpy()
                        finite_mask = np.isfinite(current)
                        finite += finite_mask.sum(axis = 0)
                        missing_values += np.isnan(current).sum(axis = 0)
                        infinite += np.isinf(current).sum(axis = 0)
                        for code, columns in indices.items():
                            valid_modules[code] += int(finite_mask[:, columns].any(axis = 1).sum())
                        digest.update(current.tobytes())
                        if iteration == 0:
                            reference[begin:end] = current
                        else:
                            expected = reference[begin:end]
                            equal = (current == expected) | (np.isnan(current) & np.isnan(expected))
                            if not equal.all():
                                rows, columns = np.nonzero(~equal)
                                emit('MARKET_INDICATOR_MISMATCH', pattern = pattern, count = len(rows),
                                     examples = [dict(timestamp = raw['kline'].timestamps[begin + int(row)],
                                                      module = fields[int(column)][0], field = fields[int(column)][1],
                                                      expected = str(expected[row, column]), actual = str(current[row, column]))
                                                 for row, column in zip(rows[:5], columns[:5])])
                            np.testing.assert_array_equal(current, expected)
                        emit('MARKET_INDICATOR_CHUNK', symbol = symbol, pattern = pattern, begin = begin, end = end,
                             compute_seconds = elapsed, vram_allocated_bytes = torch.cuda.memory_allocated())
                        del result, current, chunk, finite_mask
                        begin = end
                    counts = {code + ':' + field: dict(finite = int(finite[index]), nan = int(missing_values[index]),
                                                       infinite = int(infinite[index]))
                              for index, (code, field) in enumerate(fields)}
                emit('MARKET_INDICATOR_PROFILE', symbol = symbol, precision = 64, modules = 17, bars = bars,
                     pattern = pattern, stops = stops, initial_compile_pass = iteration == 0,
                     compute_seconds = elapsed, wall_seconds = time.perf_counter() - wall,
                     kips = bars / elapsed / 1000, indicator_kips = bars * 17 / elapsed / 1000,
                     ram_peak_bytes = memory.peak, ram_peak_delta_bytes = memory.peak - memory.initial,
                     vram_peak_bytes = torch.cuda.max_memory_allocated(),
                     vram_peak_delta_bytes = torch.cuda.max_memory_allocated() - used,
                     valid_rows_by_module = valid_modules, fields = counts, output_sha256 = digest.hexdigest())
                self.assertFalse(infinite.any(), 'Infinite indicator results in actual market data')
                if reference_counts is None:
                    reference_counts = valid_modules
                else:
                    self.assertEqual(valid_modules, reference_counts)
            except BaseException as error:
                emit('MARKET_INDICATOR_FAILURE', symbol = symbol, pattern = pattern, completed_rows = begin,
                     error_type = type(error).__name__, compute_seconds = elapsed,
                     wall_seconds = time.perf_counter() - wall,
                     vram_peak_bytes = torch.cuda.max_memory_allocated(),
                     ram_peak_bytes = memory.peak if 'memory' in locals() else psutil.Process().memory_info().rss)
                raise
            finally:
                stream.clear()
        self.assertTrue(all(reference_counts.values()), 'Some modules produced no valid rows: ' + str(reference_counts))

    @unittest.skipUnless(os.environ.get('ATM_MARKET_INDICATORS_CPU') == 'confirm',
                         'Opt-in original CPU SWING comparison on seven days of real market rows')
    def test_three_symbols_seven_day_swing_matches_cpu_exactly_with_valid_values(self):
        plugin = get_plugin('SWING')
        if not (plugin.PATH / 'analysis.py').is_file() or not (plugin.PATH / 'analysis.cu').is_file():
            self.skipTest('Original local CPU/CUDA SWING sources are required')
        module = importlib.import_module('data.common.market-analysis.' + plugin.PACKAGE + '.analysis')
        # Match gpu_full_market_config.configureAll's minute SWING_0 setup,
        # using the original CPU constructor rather than bypassing validation.
        parameters, invalid = module.construct_analysis_parameters(dict(
            SWING_Master = True, SWING_0_LineActive = True, SWING_0_SwingRange = .02))
        self.assertFalse(invalid)
        parameters = parameters['SWING_0']
        fields = plugin.FIELDS
        specs = tuple(FeatureSpec('0_SWING_0_' + field, 0, 'indicator', field, 'SWING',
                                  tuple(parameters.items()), closed = True, linearized = True) for field in fields)
        start = int(datetime(2024, 7, 1, tzinfo = timezone.utc).timestamp())
        bars = 7 * 1440 + 1
        for symbol in ('BNBUSDT', 'DASHUSDT', 'LTCUSDT'):
            with self.subTest(symbol = symbol):
                precisions, raw = load_market(symbol, start, bars)
                stream = StreamingAnalysis({symbol: precisions}, {symbol: specs}, precision = 64,
                                           max_bytes = 256 * 1024 * 1024)
                try:
                    result = stream.prepare({symbol: raw})
                    self.assertEqual(result.features.dtype, torch.float64)
                    self.assertEqual(result.features.shape, (1, bars, len(fields)))
                    gpu_values = result.features[0].cpu().numpy()
                    del result
                finally:
                    stream.clear()
                records, examples = {}, []
                checked = finite = cpu_finite = gpu_finite = mismatch = 0
                for row, timestamp in enumerate(raw['kline'].timestamps):
                    keep = module.generate(intervalID = 0, precisions = precisions, timestamp = timestamp,
                        klines = raw['kline'], depths = raw['depth'], aggTrades = raw['aggTrade'],
                        metrics = raw['metric'], analysisResults = records, **parameters)
                    linearized = module.linearize(0, 'SWING_0', records[timestamp])
                    expected = np.asarray([float('nan') if linearized['0_SWING_0_' + field] is None
                                           else linearized['0_SWING_0_' + field] for field in fields], dtype = np.float64)
                    actual = gpu_values[row]
                    equal = (actual == expected) | (np.isnan(actual) & np.isnan(expected))
                    checked += 1
                    cpu_finite += int(np.isfinite(expected).all())
                    gpu_finite += int(np.isfinite(actual).all())
                    finite += int((np.isfinite(expected) & np.isfinite(actual)).all())
                    mismatch += int((~equal).sum())
                    if not equal.all() and len(examples) < 3:
                        examples.append(dict(timestamp = int(timestamp), cpu = expected.astype(str).tolist(),
                                             gpu = actual.astype(str).tolist()))
                    self.assertIs(type(keep[0]), int)
                    self.assertGreater(keep[0], 0)
                    while len(records) > keep[0] + 1:
                        del records[next(iter(records))]
                emit('MARKET_SWING_SEVEN_DAY_COMPARISON', symbol = symbol, start = start, bars = bars,
                     swing_range = parameters['swingRange'], precision = 64, checked = checked, finite = finite,
                     cpu_finite = cpu_finite, gpu_finite = gpu_finite, mismatch = mismatch, first_mismatches = examples)
                self.assertEqual(checked, bars)
                self.assertEqual(mismatch, 0, str(examples))
                self.assertGreater(finite, 0, 'SWING produced no valid rows for ' + symbol)

    @unittest.skipUnless(os.environ.get('ATM_MARKET_INDICATORS_CPU') == 'confirm',
                         'Opt-in original CPU generate comparison on the same real market rows')
    def test_all_seventeen_original_cpu_generators_against_parallel_gpu_every_bar(self):
        symbol, start, bars, budget, _, max_bins = configuration()
        cases = settings()
        self.assertEqual(len(cases), 17)
        for code in cases:
            plugin = get_plugin(code)
            if not (plugin.PATH / 'analysis.py').is_file() or not (plugin.PATH / 'analysis.cu').is_file():
                self.skipTest('All 17 original local CPU/CUDA sources are required: ' + code)
        fields = [(code, field) for code in cases for field in (('NNA',) if code == 'NNA' else _PACKAGES[code][1])]
        specs = tuple(FeatureSpec(code + ':' + field, 0, 'indicator', field, code,
                                  tuple(cases[code].items()), closed = code != 'NNA') for code, field in fields)
        precisions, raw = load_market(symbol, start, bars)
        preflight_ivp(raw, precisions, cases['IVP'], budget, max_bins)
        gpu_model = ProfileModel()
        cpu_model = CPUProfileModel(gpu_model)
        weight_hash = hashlib.sha256()
        for name, value in gpu_model.model.state_dict().items():
            torch.testing.assert_close(cpu_model.model.state_dict()[name], value.cpu(), rtol = 0, atol = 0)
            weight_hash.update(value.cpu().numpy().tobytes())
        emit('MARKET_CPU_NNA_WEIGHTS', sha256 = weight_hash.hexdigest(), same_weights = True, inference_precision = 32)
        # Only one FP64 output matrix is retained. Original CPU state is consumed
        # one module at a time; IVP profile history never grows with total bars.
        gpu_values = np.empty((bars, len(fields)), dtype = np.float64)
        stream = StreamingAnalysis({symbol: precisions}, {symbol: specs}, precision = 64,
                                   max_bytes = budget, models = {'profile': gpu_model})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        gpu_begin = time.perf_counter()
        begin = 0
        try:
            with MemorySample() as gpu_memory:
                for end in partitions('monthly', bars):
                    result = stream.prepare({symbol: slice_market(raw, begin, end)})
                    self.assertEqual(result.features.dtype, torch.float64)
                    self.assertEqual(result.features.shape, (1, end - begin, len(fields)))
                    gpu_values[begin:end] = result.features[0].cpu().numpy()
                    del result
                    begin = end
                torch.cuda.synchronize()
            gpu_seconds = time.perf_counter() - gpu_begin
            emit('MARKET_CPU_GPU_REFERENCE', symbol = symbol, bars = bars, precision = 64, modules = 17,
                 stops = partitions('monthly', bars), seconds = gpu_seconds, kips = bars / gpu_seconds / 1000,
                 ram_peak_bytes = gpu_memory.peak, vram_peak_bytes = torch.cuda.max_memory_allocated(),
                 retained_output_bytes = gpu_values.nbytes)
        finally:
            stream.clear()
        failures = []
        for code, parameters in cases.items():
            cpu_parameters = dict(parameters)
            if code == 'NNA':
                # GPU _dependencies applies these defaults when settings only
                # specify nnCode; original CPU generate requires both arguments.
                cpu_parameters.setdefault('alpha', .5)
                cpu_parameters.setdefault('beta', 2)
            columns = [index for index, pair in enumerate(fields) if pair[0] == code]
            names = [fields[index][1] for index in columns]
            # Established CPU comparison tolerances, copied without relaxation.
            rtol, atol = (0., 2.e-5) if code == 'NNA' else (0., 0.) if code == 'IVP' else (1.e-9, 1.e-8)
            exact = np.zeros(len(columns), dtype = np.int64)
            nan_mismatch, outside, cpu_finite, gpu_finite = (exact.copy() for _ in range(4))
            maximum = np.zeros(len(columns), dtype = np.float64)
            examples, records, nna_raw = [], {}, {}
            checked, peak_records, max_profile_bytes = 0, 0, 0
            error_text = None
            cpu_memory = None
            started = time.perf_counter()
            try:
                module = importlib.import_module('data.common.market-analysis.' + get_plugin(code).PACKAGE + '.analysis')
                with MemorySample() as cpu_memory:
                    for row, timestamp in enumerate(raw['kline'].timestamps):
                        if code == 'NNA':
                            for item in cpu_model.getInputs():
                                target = item['target']
                                history = nna_raw.setdefault(target, {})
                                history[timestamp] = raw[target][timestamp]
                                while len(history) > cpu_model.getNKlines():
                                    del history[next(iter(history))]
                        keep = module.generate(intervalID = 0, precisions = precisions, timestamp = timestamp,
                            klines = raw['kline'], depths = raw['depth'], aggTrades = raw['aggTrade'],
                            metrics = raw['metric'], analysisResults = records, neuralNetworks = {'profile': cpu_model},
                            rawTimestamp = timestamp, dataRaw = nna_raw, dataAggregated = {}, **cpu_parameters)
                        expected = cpu_fields(code, module, records[timestamp], names)
                        actual = gpu_values[row, columns]
                        equal = (actual == expected) | (np.isnan(actual) & np.isnan(expected))
                        close = np.isclose(actual, expected, rtol = rtol, atol = atol, equal_nan = True)
                        exact += ~equal
                        nan_mismatch += np.isnan(actual) ^ np.isnan(expected)
                        outside += ~close
                        both = np.isfinite(actual) & np.isfinite(expected)
                        maximum[both] = np.maximum(maximum[both], np.abs(actual[both] - expected[both]))
                        cpu_finite += np.isfinite(expected)
                        gpu_finite += np.isfinite(actual)
                        if not equal.all() and len(examples) < 5:
                            for column in np.flatnonzero(~equal):
                                if len(examples) == 5:
                                    break
                                examples.append(dict(timestamp = timestamp, field = names[column],
                                    cpu = str(expected[column]), gpu = str(actual[column]),
                                    outside_tolerance = not bool(close[column])))
                        checked += 1
                        peak_records = max(peak_records, len(records))
                        if code == 'IVP':
                            max_profile_bytes = max(max_profile_bytes, sum(
                                value.nbytes for record in records.values() for value in record.values()
                                if isinstance(value, np.ndarray)))
                        # This is the original module's public memory-reference
                        # contract. Preserve every raw input and one extra result;
                        # only results beyond its declared lookback are discarded.
                        if not isinstance(keep, (tuple, list)) or type(keep[0]) is not int or keep[0] < 1:
                            raise ValueError('CPU generator did not provide a positive analysis-history reference')
                        while len(records) > keep[0] + 1:
                            del records[next(iter(records))]
                        if checked % 14400 == 0:
                            emit('MARKET_CPU_PROGRESS', module = code, checked_rows = checked, bars = bars,
                                 seconds = time.perf_counter() - started, retained_records = len(records))
            except Exception as error:
                error_text = type(error).__name__ + ': ' + str(error)
            seconds = time.perf_counter() - started
            summary = {name: dict(exact_mismatches = int(exact[index]), nan_position_mismatches = int(nan_mismatch[index]),
                                  max_absolute_error = float(maximum[index]), outside_tolerance = int(outside[index]),
                                  cpu_finite = int(cpu_finite[index]), gpu_finite = int(gpu_finite[index]))
                       for index, name in enumerate(names)}
            emit('MARKET_CPU_COMPARISON', symbol = symbol, module = code, bars = bars, checked_rows = checked,
                 rtol = rtol, atol = atol, exact_mismatches = int(exact.sum()),
                 nan_position_mismatches = int(nan_mismatch.sum()), max_absolute_error = float(maximum.max()),
                 outside_tolerance = int(outside.sum()), fields = summary, first_mismatches = examples,
                 seconds = seconds, kips = checked / seconds / 1000,
                 ram_peak_bytes = cpu_memory.peak if cpu_memory is not None else psutil.Process().memory_info().rss,
                 peak_result_records = peak_records, peak_ivp_history_array_bytes = max_profile_bytes, error = error_text)
            if error_text is not None or checked != bars or outside.any():
                failures.append(dict(module = code, checked_rows = checked, outside_tolerance = int(outside.sum()),
                                     nan_position_mismatches = int(nan_mismatch.sum()), error = error_text))
            records.clear()
            nna_raw.clear()
        self.assertFalse(failures, 'Original CPU / parallel GPU comparison failures: ' + str(failures))
