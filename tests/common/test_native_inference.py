"""Offline paired Python/standalone-LibTorch service validation.

Run only with tests/run_tests.py test_native_inference. ATM_NATIVE_TEST_EXE must
be an absolute executable path. One invocation selects exactly one architecture
(ATM_NATIVE_TEST_KIND=MLP|CNN|RNN) and device (ATM_NATIVE_TEST_DEVICE=cpu|cuda).
The default is a small smoke model. ATM_NATIVE_TEST_GB=1 selects approximately
1,000,000,000 FP32 parameter bytes and at least 12 measured requests per backend.
ATM_NATIVE_TEST_ROUNDS can increase this count. No trading/network code is used.
ATM_NATIVE_TEST_ORDER=cpp,python reverses the default python,cpp execution order.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback
import unittest

import numpy


def _fixture(connection, project, metadata):
    """Exit before any service starts, releasing all model-generation memory."""
    try:
        import torch
        from safetensors.torch import save_file
        from common.neural_networks.inference import createModel
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(1729)
        model = createModel(metadata).eval()
        directory = Path(project) / 'sys' / 'data' / 'common' / 'neural-networks'
        directory.mkdir(parents=True)
        path = directory / (metadata['neuralNetworkCode'] + '.safetensors')
        save_file(model.state_dict(), str(path), metadata={'metadata': json.dumps(metadata)})
        connection.send({'parameter_bytes': sum(p.numel() * p.element_size() for p in model.parameters()),
                         'file_bytes': path.stat().st_size, 'torch_version': str(torch.__version__)})
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        connection.close()


def _summary(values):
    ordered = sorted(values)
    position = (len(ordered) - 1) * .95
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return {'samples_ms': values, 'count': len(values), 'mean_ms': statistics.mean(values),
            'median_ms': statistics.median(values),
            'p95_ms': ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)}


def _memory(pids):
    import psutil
    members = []
    for pid in sorted(set(pids)):
        process = psutil.Process(pid)
        info = process.memory_info()
        full = process.memory_full_info()
        private = getattr(info, 'private', None)
        uss = getattr(full, 'uss', None)
        if private is None and uss is None:
            raise AssertionError('Neither private memory nor USS is available for PID ' + str(pid))
        members.append({'pid': pid, 'rss_bytes': info.rss, 'private_bytes': private, 'uss_bytes': uss,
                        'private_or_uss_bytes': private if private is not None else uss})
    return {'processes': members, 'rss_bytes': sum(p['rss_bytes'] for p in members),
            'private_bytes': sum(p['private_bytes'] for p in members)
                if all(p['private_bytes'] is not None for p in members) else None,
            'uss_bytes': sum(p['uss_bytes'] for p in members)
                if all(p['uss_bytes'] is not None for p in members) else None,
            'private_or_uss_bytes': sum(p['private_or_uss_bytes'] for p in members)}


def _gpu(pids, device):
    if device == 'cpu':
        return {'measurement': 'CPU workload; GPU memory not applicable'}
    executable = shutil.which('nvidia-smi')
    if executable is None:
        return {'measurement': 'unavailable', 'reason': 'nvidia-smi is not installed'}

    def query(kind, fields):
        result = subprocess.run([executable, '--query-' + kind + '=' + fields,
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                text=True, timeout=10,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        return [line.split(',') for line in result.stdout.splitlines() if line.strip()]

    try:
        devices = [{'index': int(row[0]), 'used_bytes': int(float(row[1])) * 1024 * 1024}
                   for row in query('gpu', 'index,memory.used')]
        result = {'device_used_bytes': sum(row['used_bytes'] for row in devices), 'devices': devices,
                  'device_measurement_scope': 'global, includes unrelated processes and driver allocations'}
        try:
            rows = query('compute-apps', 'pid,used_gpu_memory')
            processes = []
            for row in rows:
                try:
                    processes.append({'pid': int(row[0]), 'used_bytes': int(float(row[1])) * 1024 * 1024})
                except ValueError:
                    processes.append({'pid': int(row[0]), 'used_bytes': None, 'raw': row[1].strip()})
            own = [row for row in processes if row['pid'] in pids]
            available = bool(own) and all(row['used_bytes'] is not None for row in own)
            result.update(compute_processes=processes, own_processes=own,
                          own_process_used_bytes=sum(row['used_bytes'] for row in own) if available else None,
                          measurement='process and global device' if available else 'global device fallback')
        except (RuntimeError, ValueError) as error:
            result.update(measurement='global device fallback', process_query_error=str(error))
        return result
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        return {'measurement': 'unavailable', 'reason': str(error)}


class NativeInferenceTests(unittest.TestCase):
    def test_paired_services(self):
        configured = os.environ.get('ATM_NATIVE_TEST_EXE')
        if not configured:
            self.skipTest('Set ATM_NATIVE_TEST_EXE to an absolute standalone executable path')
        executable = Path(configured)
        self.assertTrue(executable.is_absolute() and executable.is_file(), configured)
        kind = os.environ.get('ATM_NATIVE_TEST_KIND', 'MLP').upper()
        device = os.environ.get('ATM_NATIVE_TEST_DEVICE', 'cpu').lower()
        large = os.environ.get('ATM_NATIVE_TEST_GB') == '1'
        rounds = int(os.environ.get('ATM_NATIVE_TEST_ROUNDS', '12' if large else '3'))
        self.assertIn(kind, ('MLP', 'CNN', 'RNN'))
        self.assertIn(device, ('cpu', 'cuda'))
        self.assertGreaterEqual(rounds, 12 if large else 2)
        order = os.environ.get('ATM_NATIVE_TEST_ORDER', 'python,cpp').split(',')
        self.assertEqual(sorted(order), ['cpp', 'python'])
        inherited_native = os.environ.pop('ATM_NNA_NATIVE_EXE', None)
        if inherited_native is not None:
            self.addCleanup(os.environ.__setitem__, 'ATM_NNA_NATIVE_EXE', inherited_native)
        rows, fields = (10, 3000) if large else (3, 4)
        target = 1_000_000_000
        if not large:
            hidden = 16
        elif kind == 'MLP':
            hidden = round((target / 4 - 1) / (rows * fields + 2))
        elif kind == 'CNN':
            hidden = round((target / 4 - 1) / (3 * fields + 2))
        else:
            # RNN: h*h + h*(inputSize+3) + 1 FP32 parameters.
            hidden = round((math.sqrt((fields + 3)**2 + 4 * (target / 4 - 1)) - fields - 3) / 2)
        code = 'NATIVE_COMPARE_' + kind
        inputs = [{'source': 'analysis', 'target': 'TREND_0', 'field': 'value' + str(index),
                   'intervalID': 0, 'normalization': 'none'} for index in range(fields)]
        metadata = {'formatVersion': 2, 'analysisScope': 'combined', 'minInterval': 0,
                    'neuralNetworkType': kind, 'nKlines': rows, 'hiddenSize': hidden,
                    'inputs': inputs, 'device': device, 'neuralNetworkCode': code}
        # Each request changes one complete row (10% of 30000 cells at 1 GB).
        # Values and generation are identical for both sequential backend runs.
        base = numpy.random.default_rng(1729).uniform(-.2, .2, (rows, fields)).astype('float32')
        prepared = []
        for step in range(rounds + 3):
            value = base.copy()
            value[-1, :] += (1 if step % 2 else -1) * (1 + step * .17)
            prepared.append(value)
        with TemporaryDirectory(prefix='native_inference_', dir=Path(__file__).parent) as project:
            fixture = self._make_fixture(project, metadata)
            if large:
                self.assertLess(abs(fixture['parameter_bytes'] - target), target * .001)
            results = []
            for backend in order:
                path = str(executable) if backend == 'cpp' else None
                results.append(self._run_backend(project, metadata, backend, path, prepared, rounds, device))
            paired = {result['backend']: result for result in results}
            left = numpy.asarray(paired['python']['outputs'], dtype=numpy.float32)
            right = numpy.asarray(paired['cpp']['outputs'], dtype=numpy.float32)
            numpy.testing.assert_allclose(right, left, rtol=2e-4, atol=2e-5)
            self.assertTrue(numpy.isfinite(left).all() and numpy.isfinite(right).all())
            changes = numpy.abs(numpy.diff(left))
            self.assertGreater(float(changes.min()), 1e-7, 'Changed inputs must produce nonconstant outputs')
            result = {'model': kind, 'device': device, 'large_benchmark': large, 'seed': 1729,
                      'model_fixture': 'single seeded untrained FP32 safetensors shared by both backends',
                      'generation_process_exited_before_services': True,
                      'target_parameter_bytes': target if large else None, 'hidden_size': hidden,
                      'input_shape': [rows, fields], 'input_elements': rows * fields,
                      'warmups': 2, 'timed_rounds': rounds, 'fixture': fixture,
                      'execution_order': order, 'backends': results,
                      'parity': {'rtol': 2e-4, 'atol': 2e-5,
                                 'maximum_absolute_error': float(numpy.abs(right - left).max()),
                                 'minimum_changed_output': float(changes.min()), 'passed': True},
                      'memory_unit': 'bytes', 'memory_scope': 'sum of controller and native child, if present',
                      'coordinator_memory_excluded': _memory([os.getpid()]),
                      'latency_boundary': 'prepared NumPy input through CPU output, including IPC and patch encoding',
                      'throughput_boundary': 'wall time for sequential measured requests; memory queries and validation excluded',
                      'forward_boundary': 'service inference_samples_ms; separately reported from full request latency',
                      'gpu_note': 'nvidia-smi actual usage; global fallback includes baseline and unrelated-process noise'}
            print('NATIVE_INFERENCE_COMPARISON_JSON=' + json.dumps(result, sort_keys=True), flush=True)

    def _make_fixture(self, project, metadata):
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_fixture, args=(child, project, metadata), name='NativeFixtureGenerator')
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(600), 'Model fixture generation exceeded 600 seconds')
            result = parent.recv()
            process.join(30)
            self.assertFalse(process.is_alive(), 'Model generator did not exit before measurement')
            self.assertEqual(process.exitcode, 0)
            self.assertNotIn('error', result, result.get('error'))
            return result
        finally:
            parent.close()
            if process.is_alive():
                process.terminate()
                process.join(5)
            process.close()

    def _run_backend(self, project, metadata, backend, executable, prepared, rounds, device):
        import psutil
        from common.neural_networks.inference_service import InferenceClient, InferenceService, InferenceServiceError
        service = InferenceService(project, period_ms=0, native_executable=executable)
        client = None
        executor = ThreadPoolExecutor(max_workers=1)
        pids = set()
        snapshots = {}

        def memory():
            stats = service.stats()
            current = [stats[name] for name in ('pid', 'native_pid') if stats.get(name)]
            pids.update(current)
            return _memory(current)

        def call(function, *arguments):
            future = executor.submit(function, *arguments)
            deadline = time.monotonic() + 600
            while not future.done():
                service.poll()
                memory()
                if time.monotonic() >= deadline:
                    self.fail('Offline inference request exceeded 600 seconds')
                time.sleep(.01)
            result = future.result()
            memory()
            return result

        def snapshot(name):
            resident = memory()
            gpu = _gpu(pids, device)
            if 'device_used_bytes' in gpu and 'device_used_bytes' in baseline_gpu:
                gpu['device_delta_from_baseline_bytes'] = gpu['device_used_bytes'] - baseline_gpu['device_used_bytes']
            snapshots[name] = {'memory': resident, 'gpu': gpu, 'stats': service.stats()}

        def predict(value):
            start = time.perf_counter_ns()
            output = proxy.forward(value)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            return elapsed, numpy.asarray(output).copy()

        baseline_gpu = _gpu([], device)
        result = None
        try:
            start = time.perf_counter_ns()
            call(service.start)
            startup_ms = (time.perf_counter_ns() - start) / 1e6
            client = InferenceClient(service.endpoint(0))
            start = time.perf_counter_ns()
            proxy, version = call(client.load, metadata['neuralNetworkCode'], 'COMPARE_OWNER')
            load_ms = (time.perf_counter_ns() - start) / 1e6
            self.assertEqual(version, 2)
            self.assertEqual(proxy.getInputs(), metadata['inputs'])
            self.assertEqual(proxy.getNKlines(), metadata['nKlines'])
            self.assertEqual(service.stats()['models'], 1)
            if executable:
                self.assertIsNotNone(service.stats().get('native_pid'))
            snapshot('loaded')
            before = service.stats()
            cold_ms, cold = call(predict, prepared[0])
            after = service.stats()
            self.assertEqual(after['tensor_bytes_transferred'] - before['tensor_bytes_transferred'], prepared[0].nbytes)
            before = after
            for value in prepared[1:3]:
                call(predict, value)
            after = service.stats()
            self.assertEqual(after['tensor_bytes_transferred'] - before['tensor_bytes_transferred'],
                             2 * len(metadata['inputs']) * 8)
            snapshot('warm')
            before_timed = service.stats()
            timings, outputs = [], []
            window_start = time.perf_counter_ns()
            for value in prepared[3:]:
                elapsed, output = predict(value)
                timings.append(elapsed)
                outputs.append(float(output.item()))
            window_ms = (time.perf_counter_ns() - window_start) / 1e6
            after_timed = service.stats()
            self.assertEqual(len(timings), rounds)
            self.assertEqual(after_timed['forwarded_samples'] - before_timed['forwarded_samples'], rounds)
            self.assertEqual(after_timed['batches'] - before_timed['batches'], rounds)
            forward_samples = after_timed['inference_samples_ms'][-rounds:]
            self.assertTrue(forward_samples)
            snapshot('measured')
            # Real batched input exercises result shape/splitting without timing
            # scheduler arrivals or adding a second large model allocation.
            batch = numpy.stack((prepared[0], prepared[1]))
            batched = call(proxy.forward, batch)
            self.assertEqual(batched.shape, (2, 1))
            numpy.testing.assert_allclose(batched[0], cold, rtol=2e-4, atol=2e-5)
            _, second = call(predict, prepared[1])
            numpy.testing.assert_allclose(batched[1], second, rtol=2e-4, atol=2e-5)
            self.assertGreaterEqual(service.stats()['max_batch_size'], 2)
            with self.assertRaises(ValueError):
                proxy.forward(numpy.zeros((1, 1), dtype=numpy.float32))
            invalid = prepared[0].copy()
            invalid[0, 0] = numpy.nan
            with self.assertRaises(ValueError):
                proxy.forward(invalid)
            with self.assertRaises(InferenceServiceError):
                call(client.load, 'NATIVE_COMPARE_MISSING', 'MISSING_OWNER')
            call(client.release, 'COMPARE_OWNER')
            self.assertEqual(service.stats()['models'], 0)
            with self.assertRaisesRegex(InferenceServiceError, 'released'):
                proxy.forward(prepared[0])
            snapshot('released')
            self.assertTrue(all(math.isfinite(value) for value in timings + outputs + forward_samples))
            result = {'backend': backend, 'service_startup_ms': startup_ms, 'model_load_ms': load_ms,
                      'startup_and_load_ms': startup_ms + load_ms, 'cold_latency_ms': cold_ms,
                      'cold_output': float(cold.item()), 'latency': _summary(timings),
                      'forward': _summary(forward_samples), 'outputs': outputs,
                      'forward_history_truncated': len(forward_samples) < rounds,
                      'throughput_requests_per_second': rounds * 1000 / window_ms,
                      'throughput_window_ms': window_ms,
                      'inverse_mean_request_latency_per_second': rounds * 1000 / sum(timings),
                      'timed_stats_before': before_timed, 'timed_stats_after': after_timed,
                      'memory_snapshots': snapshots, 'steady_memory_sample_stages': ['warm', 'measured'],
                      'memory_peak_measured': False, 'gpu_baseline': baseline_gpu,
                      'validation': {'full_payload': True, 'sparse_patch': True, 'batch_input': True,
                                     'bad_shape': True, 'nonfinite_input': True, 'missing_model': True,
                                     'model_release': True, 'released_proxy_rejected': True}}
        finally:
            if client is not None:
                client.close()
            service.close()
            executor.shutdown(wait=True, cancel_futures=True)
            service.close()
            deadline = time.monotonic() + 5
            while any(psutil.pid_exists(pid) for pid in pids) and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertFalse(any(psutil.pid_exists(pid) for pid in pids),
                             'Controller or native child survived service.close(): ' + repr(sorted(pids)))
        result['validation']['no_leaked_processes'] = True
        result['process_ids'] = sorted(pids)
        return result
