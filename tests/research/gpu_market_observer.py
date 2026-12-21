"""Opt-in read-only observation of the actual full-market GPU/CPU replays.

No product method, argument, return value, strategy or calculation is replaced.
Use only for a separate diagnostic run, with
ATM_RESEARCH_FULL_OBSERVER=confirm. FullMarketObserver uses RAM only;
ReusableMarketObserver explicitly writes/reads a caller-approved reference
directory. Importing this helper creates no files or models.
ATM_RESEARCH_OBSERVER_VERBOSE=confirm additionally prints per-symbol details;
the default result includes module totals and each failed field's first case.

    observer = FullMarketObserver(symbols, start, bars, full_spec.features)
    try:
        observer.start_gpu(gpu_simulation)  # before gpu_simulation.start()
        # Drive the unchanged GPU64 Simulation until COMPLETED.
        observer.stop_gpu()
        observer.start_cpu(cpu_simulation)  # same process/input/model/settings
        # Drive the unchanged CPU Simulation until COMPLETED.
        report = observer.stop_cpu()        # asserts coverage and exact values
    finally:
        observer.close()                   # always restore monitoring resources

Start/stop must run on the Simulation-driving thread. The caller supplies the
same ordered 50 symbols, canonical first minute and 77-feature spec. The final
case uses 86401 bars; a one-day/1440-bar preliminary run is also accepted.
GPU input has a one-row overlap after the first chunk. CPU is compared once per
raw minute, with 1h MST held from its actual closing decision. GPU buffers are
RAM np.empty, not memmap. Comparison batches are bounded and split at GPU chunk
boundaries. Observation time excludes product work and the small dispatch cost
of the monitoring callbacks; it is not an uninstrumented performance result.
"""
from collections import defaultdict
import json
import hashlib
import inspect
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np


def _emit(event, **values):
    print(json.dumps(dict(event=event, **values), sort_keys=True, allow_nan=False), flush=True)


class FullMarketObserver:
    def __init__(self, symbols, start, bars, features, *, cpu_buffer_rows=128, gpu_copy_rows=4096,
                 _retain_gpu=True):
        if os.environ.get('ATM_RESEARCH_FULL_OBSERVER') != 'confirm':
            raise ValueError('Diagnostic observation requires ATM_RESEARCH_FULL_OBSERVER=confirm')
        from gpu_full_market_config import ALL_MODULES
        from research.core.simulation.gpu.plugins import get_plugin
        self.symbols, self.features = tuple(symbols), tuple(features)
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError('Full-market observer requires distinct ordered symbols')
        self.nsymbols = len(self.symbols)
        if (type(start) is not int or start < 0 or start % 60 or type(bars) is not int or
                bars < 1):
            raise ValueError('Supply a canonical minute start and a positive replay length')
        if any(type(size) is not int or size < 1 for size in (cpu_buffer_rows, gpu_copy_rows)):
            raise ValueError('Observation buffer sizes must be positive integers')
        if len(self.features) != 77:
            raise ValueError('Full-market observer requires the actual 77-column strategy declaration')
        self.start, self.bars = start, bars
        self.cpu_buffer_rows, self.gpu_copy_rows = cpu_buffer_rows, gpu_copy_rows
        positions = {}
        for index, feature in enumerate(self.features):
            if feature.source == 'indicator':
                key = feature.analysis, feature.field
                if key in positions:
                    raise ValueError('Duplicate indicator output declaration: ' + str(key))
                if feature.interval != (5 if feature.analysis == 'MST' else 0):
                    raise ValueError('Expected 16 minute modules and hour MST')
                if feature.closed != (feature.analysis != 'NNA'):
                    raise ValueError('Unexpected closed/forming selection for ' + feature.analysis)
                positions[key] = index
        self.fields = tuple((code, field) for code in ALL_MODULES for field in get_plugin(code).FIELDS)
        if len(self.fields) != 74 or set(positions) != set(self.fields):
            raise ValueError('Expected all 74 outputs of the 17 configured modules')
        self.columns = [positions[pair] for pair in self.fields]
        self.modules = tuple(ALL_MODULES)
        self.groups = {code: [index for index, pair in enumerate(self.fields) if pair[0] == code]
                       for code in self.modules}
        self._rtol = np.asarray([0. if code in ('IVP', 'NNA') else 1.e-9 for code, _ in self.fields])
        self._atol = np.asarray([0. if code == 'IVP' else 2.e-5 if code == 'NNA' else 1.e-8
                                 for code, _ in self.fields])
        self.gpu = np.empty((self.nsymbols, bars, 77), dtype=np.float64) if _retain_gpu else None
        self._buffer = np.empty((cpu_buffer_rows, self.nsymbols, 74), dtype=np.float64)
        self._held_mst = np.full((self.nsymbols, len(self.groups['MST'])), np.nan)
        self._checked = np.zeros((self.nsymbols, 74), dtype=np.int64)
        self._exact = np.zeros_like(self._checked)
        self._outside = np.zeros_like(self._checked)
        self._nan = np.zeros_like(self._checked)
        self._cpu_finite = np.zeros_like(self._checked)
        self._gpu_finite = np.zeros_like(self._checked)
        self._maximum = np.zeros((self.nsymbols, 74), dtype=np.float64)
        self._maximum_relative = np.zeros_like(self._maximum)
        self._zero_reference_difference = np.zeros_like(self._checked)
        # Diagnostic cutoffs only. Never feed them into the actual strategy.
        self._nna_thresholds = {level:0 for level in (0.,.0001,.0002,.0003,.0004,.0005,.0006,.0007,.0008,.0009,.001,.01,.1)}
        self._nna_valid = 0
        self.first_exact, self.first_failure, self.errors = [], [], []
        self._first_failure_by_field = {}
        self._first_failure_seen = np.zeros((self.nsymbols, 74), dtype=np.bool_)
        self.seconds = defaultdict(float)
        self.gpu_rows = self.cpu_rows = self._buffer_count = 0
        self.gpu_windows, self.cpu_windows = [], []
        self.gpu_calls = self.gpu_returns = self.nested_gpu_calls = 0
        self._gpu_depth = 0
        self._active = self._slot = self._thread = None
        self._phase = 'new'
        self._plans = None

    @staticmethod
    def _signature(features):
        return tuple((feature.name, feature.interval, feature.source, feature.field,
                      feature.analysis, feature.closed) for feature in features)

    @staticmethod
    def _frame(code):
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is None:
            raise RuntimeError('Cannot inspect the monitored native replay frame')
        return frame

    def _install(self, simulation, phase):
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.simulation import Simulation
        if threading.get_ident() != (self._thread or threading.get_ident()):
            raise RuntimeError('Start/stop observation on the Simulation-driving thread')
        if tuple(simulation._Simulation__positions_def) != self.symbols:
            raise ValueError('Simulation symbol order differs from observer declaration')
        if simulation._Simulation__device != ('GPU' if phase == 'gpu' else 'CPU'):
            raise ValueError('Observation phase does not match Simulation device')
        if phase == 'gpu' and simulation._Simulation__precision != 64:
            raise ValueError('Full-market reference observation requires GPU64')
        if phase == 'gpu':
            self._chunk_bars = getattr(simulation, '_Simulation__gpuChunkDays', 30)*1440
        monitor = getattr(sys, 'monitoring', None)
        if monitor is None:
            raise RuntimeError('Local-event observation requires Python sys.monitoring')
        slot = next((slot for slot in range(5, -1, -1) if monitor.get_tool(slot) is None), None)
        if slot is None:
            raise RuntimeError('No free sys.monitoring tool id for diagnostic observation')
        self._thread = threading.get_ident()
        self._active, self._gpu_code = simulation, inspect.unwrap(GPUSimulator.evaluate).__code__
        self._cpu_code = inspect.unwrap(Simulation._Simulation__generateAnalysis).__code__
        monitor.use_tool_id(slot, 'Full-market GPU CPU observation')
        self._slot = slot
        try:
            monitor.register_callback(slot, monitor.events.PY_START, self._enter)
            monitor.register_callback(slot, monitor.events.PY_RETURN, self._leave)
            code = self._gpu_code if phase == 'gpu' else self._cpu_code
            events = monitor.events.PY_START | monitor.events.PY_RETURN if phase == 'gpu' else monitor.events.PY_RETURN
            monitor.set_local_events(slot, code, events)
        except BaseException:
            self._uninstall()
            raise

    def _uninstall(self):
        if self._slot is None:
            return
        monitor, slot = sys.monitoring, self._slot
        for code in (self._gpu_code, self._cpu_code):
            monitor.set_local_events(slot, code, 0)
        monitor.register_callback(slot, monitor.events.PY_START, None)
        monitor.register_callback(slot, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(slot)
        self._slot = self._active = None

    def _belongs(self, frame):
        while frame is not None:
            if frame.f_locals.get('self') is self._active:
                return True
            frame = frame.f_back
        return False

    def _enter(self, code, offset):
        if threading.get_ident() != self._thread or code is not self._gpu_code:
            return
        try:
            frame = self._frame(code)
            belongs = self._belongs(frame.f_back)
        except Exception as error:
            self.errors.append('GPU frame observation: ' + str(error))
            return
        if not belongs:
            return
        self._gpu_depth += 1
        if self._gpu_depth > 1:
            self.nested_gpu_calls += 1
            return
        self.gpu_calls += 1
        if self.errors:
            return
        begin = time.perf_counter()
        try:
            self._capture_gpu(frame)
        except Exception as error:
            self.errors.append('GPU observation: ' + type(error).__name__ + ': ' + str(error))
        finally:
            self.seconds['gpu_capture'] += time.perf_counter() - begin

    def _leave(self, code, offset, result):
        if threading.get_ident() != self._thread:
            return
        try:
            frame = self._frame(code)
        except Exception as error:
            self.errors.append('Return frame observation: ' + str(error))
            return
        if code is self._gpu_code:
            if self._belongs(frame.f_back) and self._gpu_depth:
                if self._gpu_depth == 1:
                    self.gpu_returns += 1
                self._gpu_depth -= 1
            return
        if code is not self._cpu_code or frame.f_locals.get('self') is not self._active or self.errors:
            return
        begin = time.perf_counter()
        try:
            self._capture_cpu(frame, result)
        except Exception as error:
            self.errors.append('CPU observation: ' + type(error).__name__ + ': ' + str(error))
        finally:
            self.seconds['cpu_capture_compare'] += time.perf_counter() - begin

    def _capture_gpu(self, frame):
        import torch
        values = frame.f_locals
        analysis, times = values['analysis'], values['timestamps']
        strategy = values['strategy']
        if (values['operation'] != 'simulation' or not values['record_events'] or
                values['precision'] != 64 or strategy.feature_count != 77 or
                not isinstance(analysis, torch.Tensor) or not analysis.is_cuda or analysis.dtype != torch.float64 or
                analysis.ndim != 3 or analysis.shape[0] != self.nsymbols or analysis.shape[2] != 77):
            raise ValueError('Expected the declared-symbol GPU64 event-recorded 77-column input')
        actual_features = self._active._Simulation__gpuSettings['features_by_symbol']
        if any(self._signature(actual_features[symbol]) != self._signature(self.features) for symbol in self.symbols):
            raise ValueError('Bound GPU feature order differs from the comparison declaration')
        timestamps = times.detach().cpu().numpy()
        length = analysis.shape[1]
        if timestamps.shape != (length,) or not np.array_equal(np.diff(timestamps), np.full(max(0, length-1), 60)):
            raise ValueError('Noncanonical GPU input timestamps')
        overlap = int(self.gpu_rows > 0)
        first = self.start + (self.gpu_rows-overlap)*60
        if not length > overlap or timestamps[0] != first or self.gpu_rows+length-overlap > self.bars:
            raise ValueError('GPU chunk gap, duplicate range or output overrun')
        if bool(values['continuation'] is not None) != bool(overlap):
            raise ValueError('GPU overlap and actual continuation checkpoint disagree')
        begin, end = self.gpu_rows, self.gpu_rows+length-overlap
        for symbol in range(self.nsymbols):
            if overlap:
                previous = analysis[symbol, 0].detach().cpu().numpy()
                stored = self.gpu[symbol, begin-1]
                if not np.all((previous == stored) | (np.isnan(previous) & np.isnan(stored))):
                    raise ValueError('GPU continuation overlap changed an input value')
            for row in range(overlap, length, self.gpu_copy_rows):
                stop = min(length, row+self.gpu_copy_rows)
                self.gpu[symbol, begin+row-overlap:begin+stop-overlap] = analysis[symbol, row:stop].detach().cpu().numpy()
        self.gpu_windows.append(dict(begin=begin, end=end, overlap=overlap, input_rows=length))
        self.gpu_rows = end

    def _cpu_plan(self, frame):
        from common.market_analysis import analyzers
        plans = []
        definitions, configured = frame.f_locals['positions_def'], frame.f_locals['simAnalyzers']
        for symbol in self.symbols:
            settings = configured[definitions[symbol]['currencyAnalysisConfigurationCode']]['analysisParams']
            actual = {(interval, code.split('_')[0]) for interval, entries in settings.items() for code in entries}
            required = {(5 if code == 'MST' else 0, code) for code in self.modules}
            if actual != required or sum(map(len, settings.values())) != 17:
                raise ValueError('CPU must actually enable 16 minute modules and exactly one hour MST: ' + symbol)
            plan = []
            for code in self.modules:
                interval = 5 if code == 'MST' else 0
                matches = [name for name in settings[interval] if name.split('_')[0] == code]
                if len(matches) != 1:
                    raise ValueError('Ambiguous CPU analysis instance: ' + symbol + '/' + code)
                module = SimpleNamespace(linearize=analyzers.ANALYSES[code]['FN_LINEARIZE'])
                indices = self.groups[code]
                plan.append((code, interval, matches[0], indices, tuple(self.fields[index][1] for index in indices), module))
            plans.append(plan)
        return plans

    def _capture_cpu(self, frame, result):
        from common import auxiliaries
        from test_gpu_market_indicators import cpu_fields
        timestamp = frame.f_locals['timestamp']
        if timestamp != self.start+self.cpu_rows*60 or self.cpu_rows >= self.bars:
            raise ValueError('CPU observation has a gap, duplicate minute or range overrun')
        if not isinstance(result, dict) or tuple(result) != self.symbols:
            raise ValueError('CPU did not generate analysis for all declared ordered symbols')
        if self._plans is None:
            self._plans = self._cpu_plan(frame)
        data = frame.f_locals['dAgg']
        opening = auxiliaries.getNextIntervalTickTimestamp(5, timestamp, nTicks=0)
        ending = auxiliaries.getNextIntervalTickTimestamp(5, opening, nTicks=1)
        mst_close = timestamp+60 == ending and opening >= self.start
        for symbol_index, symbol in enumerate(self.symbols):
            target = self._buffer[self._buffer_count, symbol_index]
            for code, interval, name, indices, fields, module in self._plans[symbol_index]:
                if code == 'MST' and not mst_close:
                    target[indices] = self._held_mst[symbol_index]
                    continue
                record = data[symbol][interval][name][opening if interval else timestamp]
                values = cpu_fields(code, module, record, fields)
                if values.shape != (len(indices),):
                    raise ValueError('CPU original output conversion changed field count')
                target[indices] = values
                if code == 'MST':
                    self._held_mst[symbol_index] = values
        self._buffer_count += 1
        self.cpu_rows += 1
        boundary = self.gpu_windows[len(self.cpu_windows)]['end']
        if self._buffer_count == self.cpu_buffer_rows or self.cpu_rows == boundary:
            self._flush()
        if self.cpu_rows == boundary:
            window = self.gpu_windows[len(self.cpu_windows)]
            self.cpu_windows.append(dict(begin=window['begin'], end=boundary,
                checked_cells=(boundary-window['begin'])*self.nsymbols*74))

    def _examples(self, destination, mask, begin, cpu, gpu):
        remaining = 8-len(destination)
        if remaining <= 0:
            return
        for flat in np.flatnonzero(mask.ravel())[:remaining]:
            row, symbol, field = np.unravel_index(flat, mask.shape)
            code, name = self.fields[field]
            destination.append(dict(symbol=self.symbols[symbol], timestamp=self.start+(begin+int(row))*60,
                module=code, field=name, cpu=str(cpu[row, symbol, field]), gpu=str(gpu[row, symbol, field])))

    def _flush(self):
        if not self._buffer_count:
            return
        count, end = self._buffer_count, self.cpu_rows
        begin = end-count
        cpu = self._buffer[:count]
        gpu = np.take(self.gpu[:, begin:end], self.columns, axis=2).transpose(1, 0, 2)
        self._compare(cpu, gpu, begin)
        self._buffer_count = 0

    def _compare(self, cpu, gpu, begin):
        count = len(cpu)
        if cpu.shape != gpu.shape or cpu.shape[1:] != (self.nsymbols, 74):
            raise ValueError('Comparison block must contain all declared symbols and 74 fields')
        nan_cpu, nan_gpu = np.isnan(cpu), np.isnan(gpu)
        exact = (cpu == gpu) | (nan_cpu & nan_gpu)
        finite_cpu, finite_gpu = np.isfinite(cpu), np.isfinite(gpu)
        finite = finite_cpu & finite_gpu
        index = self.groups['NNA'][0]
        valid = finite[:,:,index]
        self._nna_valid += int(valid.sum())
        changed = valid & ~exact[:,:,index]
        if changed.any():
            left, right = cpu[:,:,index][changed], gpu[:,:,index][changed]
            for threshold in self._nna_thresholds:
                # Three states, long / neutral / short. Both boundaries included.
                def state(values):
                    return np.sign(values) * (np.abs(values) >= threshold)
                self._nna_thresholds[threshold] += int(np.count_nonzero(state(left) != state(right)))
        absolute = np.zeros_like(cpu)
        with np.errstate(over='ignore', invalid='ignore'):
            np.subtract(gpu, cpu, out=absolute, where=finite)
        np.abs(absolute, out=absolute)
        reference = np.zeros_like(cpu)
        np.abs(cpu, out=reference, where=finite)
        close = exact | (finite & (absolute <= self._atol + self._rtol*reference))
        self._checked += count
        self._exact += (~exact).sum(axis=0)
        self._outside += (~close).sum(axis=0)
        self._nan += (nan_cpu ^ nan_gpu).sum(axis=0)
        self._cpu_finite += finite_cpu.sum(axis=0)
        self._gpu_finite += finite_gpu.sum(axis=0)
        self._maximum = np.maximum(self._maximum, absolute.max(axis=0))
        relative = np.zeros_like(absolute)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            np.divide(absolute, reference, out=relative, where=finite & (reference != 0))
        self._maximum_relative = np.maximum(self._maximum_relative, relative.max(axis=0))
        self._zero_reference_difference += (finite & (reference == 0) & (absolute != 0)).sum(axis=0)
        self._examples(self.first_exact, ~exact, begin, cpu, gpu)
        self._examples(self.first_failure, ~close, begin, cpu, gpu)
        failures = (~close).any(axis=0) & ~self._first_failure_seen
        for symbol, field in np.argwhere(failures):
            row = int(np.flatnonzero(~close[:, symbol, field])[0])
            code, name = self.fields[field]
            self._first_failure_by_field[int(symbol), int(field)] = dict(
                symbol=self.symbols[symbol], module=code, field=name,
                timestamp=self.start+(begin+row)*60,
                cpu=str(cpu[row, symbol, field]), gpu=str(gpu[row, symbol, field]))
        self._first_failure_seen |= failures
        return ~close

    def start_gpu(self, simulation):
        if self._phase != 'new':
            raise RuntimeError('GPU observation must be the first phase')
        self._install(simulation, 'gpu')
        self._phase = 'gpu'

    def stop_gpu(self):
        if self._phase != 'gpu':
            raise RuntimeError('GPU observation is not active')
        status = self._active.getStatus()
        self._uninstall()
        if status != 'COMPLETED':
            self.errors.append('GPU Simulation did not complete: ' + str(status))
        self._phase = 'gpu_failed'
        _emit('FULL_OBSERVER_GPU', unique_rows=self.gpu_rows, expected_rows=self.bars,
              input_cells=self.gpu_rows*self.nsymbols*77, windows=self.gpu_windows, calls=self.gpu_calls,
              returns=self.gpu_returns, nested_calls=self.nested_gpu_calls,
              ram_reference_bytes=0 if self.gpu is None else self.gpu.nbytes,
              observation_seconds=self.seconds['gpu_capture'], errors=self.errors)
        chunk = getattr(self._active, '_Simulation__gpuChunkDays', 30)*1440 if self._active is not None else getattr(self, '_chunk_bars', 43200)
        required_windows = (self.bars+chunk-1)//chunk
        if self.errors or self.gpu_rows != self.bars or len(self.gpu_windows) < required_windows or self.gpu_calls != self.gpu_returns:
            raise AssertionError('GPU full-market observation is incomplete: ' + repr(self.errors))
        self._phase = 'gpu_done'

    def start_cpu(self, simulation):
        if self._phase != 'gpu_done' or self.errors or self.gpu_rows != self.bars:
            raise RuntimeError('Complete GPU64 observation before CPU comparison')
        self._install(simulation, 'cpu')
        self._phase = 'cpu'

    def stop_cpu(self):
        if self._phase != 'cpu':
            raise RuntimeError('CPU observation is not active')
        status = self._active.getStatus()
        self._uninstall()
        if status != 'COMPLETED':
            self.errors.append('CPU Simulation did not complete: ' + str(status))
        self._flush()
        self._phase = 'done'
        return self._comparison_report()

    def _comparison_report(self):
        expected = self.bars*self.nsymbols*74
        missing_valid = []
        for symbol_index, symbol in enumerate(self.symbols):
            modules = {}
            for code, indices in self.groups.items():
                modules[code] = dict(checked_cells=int(self._checked[symbol_index, indices].sum()),
                    expected_cells=self.bars*len(indices), exact_mismatches=int(self._exact[symbol_index, indices].sum()),
                    nan_position_mismatches=int(self._nan[symbol_index, indices].sum()),
                    outside_tolerance=int(self._outside[symbol_index, indices].sum()),
                    max_finite_absolute_error=(float(self._maximum[symbol_index, indices].max())
                        if np.isfinite(self._maximum[symbol_index, indices].max())
                        else str(self._maximum[symbol_index, indices].max())),
                    cpu_finite=int(self._cpu_finite[symbol_index, indices].sum()),
                    gpu_finite=int(self._gpu_finite[symbol_index, indices].sum()))
                if not modules[code]['cpu_finite'] or not modules[code]['gpu_finite']:
                    missing_valid.append(symbol + '/' + code)
            if os.environ.get('ATM_RESEARCH_OBSERVER_VERBOSE') == 'confirm':
                _emit('FULL_OBSERVER_SYMBOL', symbol=symbol, modules=modules)
        module_totals = {}
        for code, indices in self.groups.items():
            maximum = float(self._maximum[:, indices].max())
            module_totals[code] = dict(checked_cells=int(self._checked[:, indices].sum()),
                expected_cells=self.bars*self.nsymbols*len(indices), fields=len(indices),
                exact_mismatches=int(self._exact[:, indices].sum()),
                nan_position_mismatches=int(self._nan[:, indices].sum()),
                outside_tolerance=int(self._outside[:, indices].sum()),
                max_finite_absolute_error=maximum if np.isfinite(maximum) else str(maximum),
                cpu_finite=int(self._cpu_finite[:, indices].sum()),
                gpu_finite=int(self._gpu_finite[:, indices].sum()))
        failed_fields = []
        for (symbol, field), first in sorted(self._first_failure_by_field.items()):
            failed_fields.append(dict(first, outside_tolerance=int(self._outside[symbol, field]),
                                      nan_position_mismatches=int(self._nan[symbol, field])))
        field_totals = []
        for index, (code, field) in enumerate(self.fields):
            relative = float(self._maximum_relative[:,index].max()*100)
            absolute = float(self._maximum[:,index].max())
            field_totals.append(dict(module=code,field=field,checked_cells=int(self._checked[:,index].sum()),
                exact_mismatches=int(self._exact[:,index].sum()),outside_tolerance=int(self._outside[:,index].sum()),
                nan_position_mismatches=int(self._nan[:,index].sum()),
                max_absolute_error=absolute if np.isfinite(absolute) else str(absolute),
                max_relative_error_percent_nonzero_cpu=relative if np.isfinite(relative) else str(relative),
                zero_cpu_nonzero_difference=int(self._zero_reference_difference[:,index].sum())))
        report = dict(symbols=self.nsymbols, bars=self.bars, modules=17, fields=74, gpu_input_fields=77,
            checked_symbols=int(np.all(self._checked == self.bars, axis=1).sum()),
            observed_symbols=int((self._checked > 0).any(axis=1).sum()),
            module_totals=module_totals, field_totals=field_totals, failed_fields=failed_fields,
            checked_cells=int(self._checked.sum()), expected_cells=expected, cpu_rows=self.cpu_rows,
            gpu_rows=self.gpu_rows, gpu_windows=self.gpu_windows, cpu_windows=self.cpu_windows,
            nan_position_mismatches=int(self._nan.sum()), outside_tolerance=int(self._outside.sum()),
            exact_mismatches=int(self._exact.sum()), first_exact=self.first_exact, first_failure=self.first_failure,
            no_finite_module_results=missing_valid, no_finite_results_fatal=self.bars != 1440,
            observation_seconds=dict(self.seconds), errors=self.errors,
            instrumented_diagnostic=True, performance_result=False,
            preliminary=self.bars == 1440, final_60_days_plus_one=self.bars == 86401,
            mst_alignment='NaN before first eligible hour close, then closing original result held until next close',
            tolerances={code: dict(rtol=float(self._rtol[indices[0]]), atol=float(self._atol[indices[0]]))
                        for code, indices in self.groups.items()})
        _emit('NNA_DECISION_SENSITIVITY', valid=self._nna_valid, discrepancies=self._nna_thresholds,
              diagnostic_only=True, policy='sign if abs(score) >= cutoff else neutral')
        self.report = report
        _emit('FULL_OBSERVER_RESULT', **report)
        if (self.errors or self.cpu_rows != self.bars or not np.all(self._checked == self.bars) or
                len(self.cpu_windows) != len(self.gpu_windows) or self._exact.any() or
                self._nan.any() or self._outside.any() or
                (missing_valid and self.bars != 1440)):
            raise AssertionError('Full-market GPU64/CPU exact output comparison failed: ' + repr(report))
        return report

    def close(self):
        self._uninstall()
        self.gpu = self._buffer = None
        self._phase = 'closed'


class ReusableMarketObserver(FullMarketObserver):
    """Record CPU once, then compare any number of separate GPU64 runs.

    Supply an existing caller-approved directory strictly below tests/research.
    mode='record_cpu': start_cpu(sim), run CPU normally, stop_cpu() publishes
    cpu_reference.json only after complete coverage, flush/fsync and a file hash.
    mode='compare_gpu': start_gpu(sim), run GPU normally, stop_gpu() compares all
    windows before raising for numeric mismatches. Always call close().

    Existing reference files are never overwritten. Interrupted recording keeps
    cpu_reference.incomplete.json; readers reject it. The caller owns cleanup.
    details=True writes bounded per-field mismatch samples to a unique JSONL in
    the same directory, never to product/model or arbitrary external paths.
    """
    def __init__(self, symbols, start, bars, features, *, reference_dir, mode,
                 details=False, detail_limit_per_field=64, cpu_buffer_rows=128, gpu_copy_rows=1024):
        if mode not in ('record_cpu', 'compare_gpu'):
            raise ValueError('Reference mode must be record_cpu or compare_gpu')
        if type(details) is not bool or type(detail_limit_per_field) is not int or detail_limit_per_field < 1:
            raise ValueError('Detailed comparison requires a boolean and positive per-field sample limit')
        directory = Path(reference_dir)
        root = Path(__file__).resolve().parent
        resolved = directory.resolve()
        if not directory.is_dir() or resolved == root or not resolved.is_relative_to(root):
            raise ValueError('Use an existing caller-approved directory strictly under tests/research')
        if any(path.is_symlink() for path in (directory, *directory.parents) if path != root.parent):
            raise ValueError('Reference directory cannot traverse a symlink')
        super().__init__(symbols, start, bars, features, cpu_buffer_rows=cpu_buffer_rows,
                         gpu_copy_rows=gpu_copy_rows, _retain_gpu=False)
        self.mode, self.directory = mode, resolved
        self._data_path = resolved / 'cpu_reference.npy'
        self._manifest_path = resolved / 'cpu_reference.json'
        self._pending_path = resolved / 'cpu_reference.incomplete.json'
        self._reference = self._manifest = self._identity_value = None
        self._details = details
        self._detail_limit = detail_limit_per_field
        self._detail_counts = np.zeros((self.nsymbols, 74), dtype=np.int64)
        self._detail_stream = self._detail_path = None
        self._last_gpu_row = None
        self._created_time = time.perf_counter()
        self._progress_rows, self._progress_time = 0, time.perf_counter()
        self._static = self._metadata()
        if mode == 'record_cpu':
            if any(path.exists() for path in (self._data_path, self._manifest_path, self._pending_path)):
                raise FileExistsError('Reference artifacts already exist; use a fresh caller-owned test directory')
            self._write_json(self._pending_path, dict(self._static, status='recording', recorded_rows=0), exclusive=True)
            # Exclusive creation avoids overwriting even a concurrently created
            # file. The normal .npy header permits standard mmap reading later.
            with self._data_path.open('xb') as stream:
                np.lib.format.write_array_header_2_0(stream, dict(
                    descr=np.dtype(np.float64).str, fortran_order=False, shape=(bars, self.nsymbols, 74)))
                offset = stream.tell()
                stream.truncate(offset + bars*self.nsymbols*74*8)
            self._reference = np.memmap(self._data_path, mode='r+', dtype=np.float64,
                                        shape=(bars, self.nsymbols, 74), offset=offset)
        else:
            self._load_reference()

    def _metadata(self):
        return dict(format='research-cpu-analysis-reference-v1', start=self.start,
            end_exclusive=self.start+self.bars*60, bars=self.bars, symbols=list(self.symbols),
            modules=list(self.modules), fields=[list(pair) for pair in self.fields],
            features=[list(item) for item in self._signature(self.features)],
            dtype=np.dtype(np.float64).str, shape=[self.bars, self.nsymbols, 74], expected_cells=self.bars*self.nsymbols*74,
            mst_alignment='NaN before first eligible hour close, then close held',
            tolerances={code: [float(self._rtol[indices[0]]), float(self._atol[indices[0]])]
                        for code, indices in self.groups.items()})

    @staticmethod
    def _hash(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    @staticmethod
    def _write_json(path, value, *, exclusive=False):
        if exclusive:
            with path.open('x', encoding='utf-8') as stream:
                json.dump(value, stream, sort_keys=True, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            return
        with path.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())

    def _load_reference(self):
        if not self._manifest_path.is_file() or not self._data_path.is_file():
            raise ValueError('CPU reference is missing or incomplete; do not use interrupted artifacts')
        for path in (self._data_path, self._manifest_path):
            if path.is_symlink() or path.resolve().parent != self.directory:
                raise ValueError('Reference artifact escapes the approved directory')
        with self._manifest_path.open(encoding='utf-8') as stream:
            manifest = json.load(stream)
        if any(manifest.get(key) != value for key, value in self._static.items()):
            raise ValueError('Reference module/date/symbol/field/precision metadata does not match')
        if (manifest.get('status') != 'complete' or manifest.get('recorded_rows') != self.bars or
                manifest.get('recorded_cells') != self.bars*self.nsymbols*74 or
                manifest.get('file_bytes') != self._data_path.stat().st_size):
            raise ValueError('CPU reference completeness or file-size check failed')
        begin = time.perf_counter()
        if self._hash(self._data_path) != manifest.get('sha256'):
            raise ValueError('CPU reference file integrity check failed')
        self._reference = np.load(self._data_path, mmap_mode='r', allow_pickle=False)
        if (self._reference.shape != (self.bars, self.nsymbols, 74) or self._reference.dtype != np.float64 or
                not self._reference.flags.c_contiguous):
            raise ValueError('CPU reference .npy layout does not match the declared observations')
        self.seconds['reference_verify'] += time.perf_counter()-begin
        self._manifest = manifest

    def _identity(self, simulation):
        import torch
        from common.market_analysis import analyzers
        from common.neural_networks.model_store import inferenceModelPath
        definitions = simulation._Simulation__positions_def
        configured = simulation._Simulation__analyzers
        settings, precisions, models, sources = {}, {}, {}, {}
        for symbol in self.symbols:
            definition = definitions[symbol]
            settings[symbol] = configured[definition['currencyAnalysisConfigurationCode']]['analysisParams']
            precisions[symbol] = definition['precisions']
            for entries in settings[symbol].values():
                for value in entries.values():
                    if 'nnCode' in value:
                        code = value['nnCode']
                        if code not in models:
                            models[code] = self._hash(inferenceModelPath(simulation.path_project, code))
        for code in self.modules:
            path = analyzers.ANALYSES[code]['FN_GENERATE'].__code__.co_filename
            sources[code] = self._hash(path)
        # JSON normalization handles integer timeframe keys identically in the
        # writer and reader without treating a temporary project path as input.
        return json.loads(json.dumps(dict(analysis_parameters=settings, precisions=precisions,
            models_sha256=models, cpu_sources_sha256=sources,
            inference_precision=simulation._Simulation__inferencePrecision,
            runtime=dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__))),
            sort_keys=True, allow_nan=False))

    def _check_identity(self, simulation):
        if self._identity_value is not None:
            return
        value = self._identity(simulation)
        if self.mode == 'compare_gpu' and value != self._manifest.get('identity'):
            raise ValueError('CPU reference settings/precisions/model weights/CPU source do not match this replay')
        self._identity_value = value

    def start_cpu(self, simulation):
        if self.mode != 'record_cpu' or self._phase != 'new':
            raise RuntimeError('CPU-only recording starts once in record_cpu mode')
        if simulation._Simulation__analyzers is not None:
            self._check_identity(simulation)
        self._install(simulation, 'cpu')
        self._phase = 'cpu'
        self._progress(force=True)

    def _cpu_plan(self, frame):
        self._check_identity(self._active)
        return super()._cpu_plan(frame)

    def _capture_cpu(self, frame, result):
        if self.mode != 'record_cpu':
            return super()._capture_cpu(frame, result)
        # The base capture computes the original 74 outputs, including hour MST
        # alignment. A single logical reference window bounds its final flush.
        if not self.gpu_windows:
            self.gpu_windows = [dict(begin=0, end=self.bars, overlap=0, input_rows=self.bars)]
        return super()._capture_cpu(frame, result)

    def _flush(self):
        if self.mode != 'record_cpu':
            return super()._flush()
        if not self._buffer_count:
            return
        end, count = self.cpu_rows, self._buffer_count
        block = self._buffer[:count]
        self._reference[end-count:end] = block
        self._checked += count
        self._cpu_finite += np.isfinite(block).sum(axis=0)
        self._buffer_count = 0
        self._progress()

    def _progress(self, *, force=False):
        now = time.perf_counter()
        if not force and self.cpu_rows-self._progress_rows < 1440 and now-self._progress_time < 30:
            return
        value = dict(self._static, status='recording', recorded_rows=self.cpu_rows,
            recorded_cells=int(self._checked.sum()), observation_seconds=dict(self.seconds),
            elapsed_seconds=now-self._created_time,
            simulation_status=None if self._active is None else self._active.getStatus(),
            last_observed_timestamp=None if not self.cpu_rows else self.start+(self.cpu_rows-1)*60)
        self._write_json(self._pending_path, value)
        self._progress_rows, self._progress_time = self.cpu_rows, now
        _emit('FULL_REFERENCE_PROGRESS', rows=self.cpu_rows, bars=self.bars,
              cells=int(self._checked.sum()), observation_seconds=dict(self.seconds),
              elapsed_seconds=value['elapsed_seconds'], simulation_status=value['simulation_status'])

    def progress(self):
        """Caller may poll during fetch waits; this never drives the replay."""
        if self.mode == 'record_cpu' and self._phase == 'cpu':
            self._progress(force=True)
        else:
            _emit('FULL_REFERENCE_PROGRESS', mode=self.mode, phase=self._phase,
                  gpu_rows=self.gpu_rows, cpu_rows=self.cpu_rows, bars=self.bars,
                  elapsed_seconds=time.perf_counter()-self._created_time,
                  simulation_status=None if self._active is None else self._active.getStatus())

    def stop_cpu(self):
        if self.mode != 'record_cpu' or self._phase != 'cpu':
            raise RuntimeError('CPU-only recording is not active')
        status = self._active.getStatus()
        self._uninstall()
        self._flush()
        if status != 'COMPLETED':
            self.errors.append('CPU reference Simulation did not complete: ' + str(status))
        missing = [symbol+'/'+code for index, symbol in enumerate(self.symbols)
                   for code, columns in self.groups.items() if not self._cpu_finite[index, columns].any()]
        self._progress(force=True)
        if (self.errors or self.cpu_rows != self.bars or not np.all(self._checked == self.bars) or
                self._identity_value is None or (missing and self.bars != 1440)):
            self._phase = 'cpu_failed'
            raise AssertionError('CPU reference is incomplete: ' + repr(dict(errors=self.errors, rows=self.cpu_rows, no_finite=missing)))
        begin = time.perf_counter()
        self._reference.flush()
        with self._data_path.open('r+b') as stream:
            os.fsync(stream.fileno())
        manifest = dict(self._static, status='complete', recorded_rows=self.cpu_rows,
            recorded_cells=int(self._checked.sum()), file_bytes=self._data_path.stat().st_size,
            sha256=self._hash(self._data_path), identity=self._identity_value,
            no_finite_module_results=missing, observation_seconds=dict(self.seconds))
        if self._manifest_path.exists():
            raise FileExistsError('Completed reference manifest already exists')
        self._write_json(self._manifest_path, manifest)
        self._write_json(self._pending_path, dict(status='complete', manifest=self._manifest_path.name))
        self.seconds['reference_finalize'] += time.perf_counter()-begin
        self._phase, self._manifest = 'reference_done', manifest
        _emit('FULL_REFERENCE_COMPLETE', path=str(self._data_path), rows=self.cpu_rows,
              cells=int(self._checked.sum()), sha256=manifest['sha256'],
              observation_seconds=dict(self.seconds))
        return manifest

    def start_gpu(self, simulation):
        if self.mode != 'compare_gpu' or self._phase != 'new':
            raise RuntimeError('GPU-only comparison starts once in compare_gpu mode')
        self._chunk_bars = getattr(simulation, '_Simulation__gpuChunkDays', 30)*1440
        if simulation._Simulation__analyzers is not None:
            self._check_identity(simulation)
        self._install(simulation, 'gpu')
        self._phase = 'gpu'

    def _capture_gpu(self, frame):
        if self.mode != 'compare_gpu':
            raise RuntimeError('GPU capture is unavailable while recording CPU')
        import torch
        self._check_identity(self._active)
        values = frame.f_locals
        analysis, times = values['analysis'], values['timestamps']
        if (values['operation'] != 'simulation' or not values['record_events'] or values['precision'] != 64 or
                values['strategy'].feature_count != 77 or not isinstance(analysis, torch.Tensor) or
                not analysis.is_cuda or analysis.dtype != torch.float64 or
                analysis.ndim != 3 or analysis.shape[0] != self.nsymbols or analysis.shape[2] != 77):
            raise ValueError('Expected the declared-symbol GPU64 77-column evaluation input')
        actual = self._active._Simulation__gpuSettings['features_by_symbol']
        if any(self._signature(actual[symbol]) != self._signature(self.features) for symbol in self.symbols):
            raise ValueError('GPU feature declaration differs from the recorded reference')
        timestamps = times.detach().cpu().numpy()
        length = analysis.shape[1]
        overlap = int(self.gpu_rows > 0)
        begin, end = self.gpu_rows, self.gpu_rows+length-overlap
        if (timestamps.shape != (length,) or length <= overlap or end > self.bars or
                timestamps[0] != self.start+(begin-overlap)*60 or
                not np.all(np.diff(timestamps) == 60) or
                bool(values['continuation'] is not None) != bool(overlap)):
            raise ValueError('GPU reference comparison has a gap, duplicate or invalid continuation')
        if overlap:
            previous = analysis[:, 0].detach().cpu().numpy()
            if not np.all((previous == self._last_gpu_row) | (np.isnan(previous) & np.isnan(self._last_gpu_row))):
                raise ValueError('GPU continuation overlap changed an actual input value')
        for row in range(overlap, length, self.gpu_copy_rows):
            stop = min(length, row+self.gpu_copy_rows)
            first, last = begin+row-overlap, begin+stop-overlap
            downloaded = analysis[:, row:stop].detach().cpu().numpy()
            gpu = np.take(downloaded, self.columns, axis=2).transpose(1, 0, 2)
            cpu = self._reference[first:last]
            self._compare(cpu, gpu, first)
        self._last_gpu_row = analysis[:, -1].detach().cpu().numpy().copy()
        self.gpu_windows.append(dict(begin=begin, end=end, overlap=overlap, input_rows=length))
        self.cpu_windows.append(dict(begin=begin, end=end, checked_cells=(end-begin)*self.nsymbols*74))
        self.gpu_rows = self.cpu_rows = end
        _emit('FULL_REFERENCE_WINDOW', begin=begin, end=end, overlap=overlap,
              checked_cells=int(self._checked.sum()), outside_tolerance=int(self._outside.sum()),
              nan_position_mismatches=int(self._nan.sum()))

    def _compare(self, cpu, gpu, begin):
        failed = super()._compare(cpu, gpu, begin)
        if not self._details:
            return
        # Detailed files are diagnostic samples, not another unbounded history.
        for symbol, field in np.argwhere(failed.any(axis=0)):
            remaining = self._detail_limit-int(self._detail_counts[symbol, field])
            if remaining <= 0:
                continue
            if self._detail_stream is None:
                self._detail_path = self.directory / ('gpu_compare_'+uuid.uuid4().hex+'.jsonl')
                self._detail_stream = self._detail_path.open('x', encoding='utf-8')
            code, name = self.fields[field]
            for row in np.flatnonzero(failed[:, symbol, field])[:remaining]:
                value = dict(symbol=self.symbols[symbol], module=code, field=name,
                    timestamp=self.start+(begin+int(row))*60,
                    cpu=str(cpu[row, symbol, field]), gpu=str(gpu[row, symbol, field]),
                    rtol=float(self._rtol[field]), atol=float(self._atol[field]))
                self._detail_stream.write(json.dumps(value, sort_keys=True, allow_nan=False)+'\n')
                self._detail_counts[symbol, field] += 1
        if self._detail_stream is not None:
            self._detail_stream.flush()

    def _comparison_report(self):
        _emit('FULL_REFERENCE_COMPARISON', reference=str(self._data_path),
              sha256=self._manifest['sha256'], details=None if self._detail_path is None else str(self._detail_path),
              detail_samples=int(self._detail_counts.sum()), detail_limit_per_field=self._detail_limit)
        return super()._comparison_report()

    def stop_gpu(self):
        if self.mode != 'compare_gpu':
            raise RuntimeError('GPU-only reference comparison is not selected')
        if len(self.gpu_windows) != (self.bars+self._chunk_bars-1)//self._chunk_bars:
            self.errors.append('GPU replay did not expose every expected configured input window')
        super().stop_gpu()
        self._phase = 'done'
        return self._comparison_report()

    def close(self):
        if self._detail_stream is not None:
            self._detail_stream.close()
            self._detail_stream = None
        if isinstance(self._reference, np.memmap):
            if self.mode == 'record_cpu':
                self._reference.flush()
            self._reference._mmap.close()
        self._reference = None
        super().close()
