"""Offline service smoke tests and opt-in, spawned-client inference benchmark.

Run only through tests/run_tests.py test_inference_service.  The smoke test uses
small real safetensors models.  ATM_SERVICE_BENCH=1 selects the 100 MB benchmark;
ATM_BENCH_MODEL=MLP|CNN|RNN, ATM_BENCH_DEVICE=cpu|cuda,
ATM_SERVICE_BENCH_MODE=local|service|compare, ATM_SERVICE_BENCH_PERIODS=100
(or 0,10,50,100), ATM_SERVICE_BENCH_CLIENTS=2 (2, 3, or 10), and
ATM_SERVICE_BENCH_SAMPLES=4 select the workload.  LOCAL does not import the
service.  Each invocation runs one architecture/device to avoid CUDA residue.
"""
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time
import traceback
import unittest


def _configureTorch():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A preceding test may already have initialized the interop pool.
        pass
    torch.manual_seed(1729)
    return torch


def _features():
    """The exact original neural benchmark's 15 * 20 * 100 input recipe."""
    from common import auxiliaries
    timestamp = 1797292800
    inputs, aggregated = [], {}
    norms = ('minmax', 'zscore', 'maxabs', 'none')
    for interval in range(15):
        current = auxiliaries.getNextIntervalTickTimestamp(intervalID=interval, timestamp=timestamp, nTicks=0)
        ticks = list(reversed(auxiliaries.getTimestampList_byNTicks(intervalID=interval, timestamp=current, nTicks=100)))
        history = {tick: {} for tick in ticks}
        for field in range(20):
            index = interval * 20 + field
            name = 'value' + str(field)
            inputs.append({'source': 'analysis', 'target': 'TREND_0', 'field': name,
                           'intervalID': interval, 'normalization': norms[index % 4]})
            for row, tick in enumerate(ticks):
                history[tick][name] = (0.2 + index * 0.001 + 0.15 * math.sin(row * 0.09 + index * 0.13)
                                       + row * 0.0002)
        aggregated[interval] = {'TREND_0': history}
    return timestamp, inputs, aggregated


def _change(aggregated, step):
    # Replace immutable forming rows, as the actual stableRows feature cache
    # requires. Only 75 unnormalized cells change, retaining the 30000 inputs.
    for interval, group in aggregated.items():
        history = group['TREND_0']
        tick = max(history)
        row = dict(history[tick])
        for field in range(3, 20, 4):
            index = interval * 20 + field
            base = 0.2 + index * 0.001 + 0.15 * math.sin(99 * 0.09 + index * 0.13) + 99 * 0.0002
            row['value' + str(field)] = base + (5 * math.sin(step * 1.37 + index * 0.13) if step else 0)
        history[tick] = row


def _memory(pid):
    import psutil
    try:
        process = psutil.Process(pid)
        info = process.memory_info()
        private = getattr(info, 'private', None)
        metric = 'private'
        if private is None:
            private = getattr(process.memory_full_info(), 'uss', None)
            metric = 'uss'
        return {'pid': pid, 'rss_bytes': info.rss, 'private_bytes': private, 'private_metric': metric}
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return {'pid': pid, 'rss_bytes': 0, 'private_bytes': None, 'private_metric': 'unavailable'}


def _cudaMemory(torch, device):
    return {'cuda_allocated_bytes': torch.cuda.memory_allocated() if device == 'cuda' else 0,
            'cuda_reserved_bytes': torch.cuda.memory_reserved() if device == 'cuda' else 0,
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved() if device == 'cuda' else 0}


def _summary(samples):
    ordered = sorted(samples)
    position = (len(ordered) - 1) * .95
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return {'count': len(samples), 'samples_ms': samples, 'mean_ms': statistics.mean(samples),
            'median_ms': statistics.median(samples),
            'p95_ms': ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)}


def _clientWorker(connection, project, code, endpoint, device, samples, references, smoke):
    """One real Analyzer-equivalent process, never an in-parent proxy mock."""
    client = None
    try:
        torch = _configureTorch()
        from common.neural_networks.features import InputTensorCache, buildInputTensor
        # Dedicated Analyzer processes must never initialize CUDA merely to
        # collect metrics. Their CUDA allocation is zero by construction.
        memoryDevice = device if endpoint is None else 'cpu'
        start = time.perf_counter()
        if endpoint is None:
            from common.neural_networks.inference import createInferenceModel
            from common.neural_networks.model_store import loadInferenceData
            data = loadInferenceData(project, code)
            model = createInferenceModel(data, device=device)
            version = data['formatVersion']
            del data
        else:
            from common.neural_networks.inference_service import InferenceClient
            client = InferenceClient(endpoint)
            model, version = client.load(code, 'BENCH_OWNER')
        if version != 2 or model is None:
            raise AssertionError('Expected a complete formatVersion 2 inference model')
        timestamp, inputs, aggregated = _features()
        cache = InputTensorCache(inputs, 100, stableRows=True)
        if model.getInputs() != inputs or model.getNKlines() != 100:
            raise AssertionError('Proxy metadata differs from the real model')
        gc.collect()
        connection.send({'stage': 'ready', 'pid': os.getpid(), 'load_ms': (time.perf_counter() - start) * 1000,
                         'memory': _memory(os.getpid()), **_cudaMemory(torch, memoryDevice)})
        step = 0

        def prepare(index):
            _change(aggregated, index)
            tensor = cache.build(timestamp, {}, aggregated, {})
            if tensor is None:
                raise AssertionError('Feature cache returned no tensor')
            # Reference rebuilding and comparisons are explicitly off-clock.
            rebuilt = buildInputTensor(inputs, 100, timestamp, {}, aggregated)
            torch.testing.assert_close(tensor, rebuilt, rtol=0, atol=0)
            return tensor

        def predict(tensor):
            started = time.perf_counter_ns()
            output = model.forward(tensor).detach().cpu()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            return elapsed, output.item()

        def check(output, index):
            torch.testing.assert_close(torch.tensor([output], dtype=torch.float32),
                                       torch.tensor([references[index]], dtype=torch.float32),
                                       rtol=2e-4, atol=2e-5)

        def forward():
            nonlocal step
            elapsed, output = predict(prepare(step))
            check(output, step)
            step += 1
            return elapsed, output

        if connection.recv() != 'cold':
            raise AssertionError('Missing cold barrier')
        elapsed, output = forward()
        connection.send({'stage': 'cold', 'latency_ms': elapsed, 'output': output,
                         'memory': _memory(os.getpid()), **_cudaMemory(torch, memoryDevice)})
        if connection.recv() != 'warm':
            raise AssertionError('Missing warmup barrier')
        forward()
        if device == 'cuda' and endpoint is None:
            torch.cuda.reset_peak_memory_stats()
        # The latency boundary begins after features are ready. Preserve each
        # cache result before the next in-place update, validate every result,
        # and place all clients at the barrier before starting throughput time.
        preparedStarted = time.perf_counter_ns()
        prepared = [prepare(step + index).clone() for index in range(samples)]
        preparationMs = (time.perf_counter_ns() - preparedStarted) / 1e6
        connection.send({'stage': 'warm', 'memory': _memory(os.getpid()),
                         'feature_preparation_and_validation_ms': preparationMs,
                         **_cudaMemory(torch, memoryDevice)})
        if connection.recv() != 'measure':
            raise AssertionError('Missing measurement barrier')
        timings, outputs = [], []
        start = time.perf_counter_ns()
        for tensor in prepared:
            elapsed, output = predict(tensor)
            timings.append(elapsed)
            outputs.append(output)
        end = time.perf_counter_ns()
        for index, output in enumerate(outputs):
            check(output, step + index)
        step += samples
        pure = []
        if endpoint is None:
            actual = model._InferenceModel__model
            resident = cache.build(timestamp, {}, aggregated, {}).unsqueeze(0).to(device)
            with torch.inference_mode():
                for _ in range(2):
                    if device == 'cuda': torch.cuda.synchronize()
                    started = time.perf_counter_ns()
                    actual(resident)
                    if device == 'cuda': torch.cuda.synchronize()
                    pure.append((time.perf_counter_ns() - started) / 1e6)
        if smoke and client is not None:
            # Another CA owner in the same Analyzer must remain usable when
            # the first CA releases its ownership of this shared model.
            second, secondVersion = client.load(code, 'SECOND_CA')
            if secondVersion != version:
                raise AssertionError('Owner load changed model format')
            client.release('BENCH_OWNER')
            torch.testing.assert_close(second.forward(cache.build(timestamp, {}, aggregated, {})).cpu(),
                                       torch.tensor([references[step - 1]]), rtol=2e-4, atol=2e-5)
            client.release('SECOND_CA')
        connection.send({'stage': 'done', 'timings': _summary(timings), 'outputs': outputs,
                         'pure_inference': _summary(pure) if pure else None,
                         'measurement_start_ns': start, 'measurement_end_ns': end,
                         'memory': _memory(os.getpid()), **_cudaMemory(torch, memoryDevice)})
        if connection.recv() != 'close':
            raise AssertionError('Missing cleanup barrier')
    except BaseException:
        try:
            connection.send({'stage': 'error', 'traceback': traceback.format_exc()})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if client is not None:
            client.close()
        connection.close()


class InferenceServiceTests(unittest.TestCase):
    def test_queue_policy_measured_signals_zero_wait_and_executing_exclusion(self):
        from common.neural_networks.inference_service import QueueBatchQueue
        queue = QueueBatchQueue()
        try:
            queue.add('a', 'a0', 10.0)
            queue.add('a', 'a1', 10.001)
            self.assertEqual(queue.waiting_count('a'), 2)
            key, items, decision = queue.pop_ready(10.002)
            self.assertEqual((key, items), ('a', ['a0', 'a1']))
            self.assertEqual(queue.waiting_count(), 0)
            self.assertEqual(decision['q'], 1.5)
            self.assertEqual(decision['b'], 1)
            self.assertAlmostEqual(decision['target_ms'], 100 * .5 / (.5 + 10))
            self.assertTrue(decision['initial_zero'])
            self.assertEqual(decision['deadline_ms'], 0)
            queue.record_success('a', 2)
            queue.add('a', 'a2', 20.0)
            # Requests already popped for execution no longer count as waiting.
            self.assertEqual(queue.waiting_count('a'), 1)
            self.assertIsNone(queue.pop_ready(20.0))
            key, items, decision = queue.pop_ready(20.1)
            self.assertEqual(items, ['a2'])
            self.assertAlmostEqual(decision['q'], 4 / 3)
            self.assertEqual(decision['b'], 2)
            expected = 100 * (decision['q'] - 1) / (decision['q'] - 1 + 10 * decision['b'])
            self.assertAlmostEqual(decision['target_ms'], expected)
            self.assertAlmostEqual(decision['deadline_ms'], expected)
            self.assertFalse(decision['initial_zero'])
        finally:
            queue.close()

    def test_queue_policy_recent_windows_model_independence_and_cleanup(self):
        from common.neural_networks.inference_service import QueueBatchQueue
        queue = QueueBatchQueue()
        try:
            for index in range(40):
                queue.add('a', index, 10.0 + index * .00001)
            queue.add('b', 'independent', 10.001)
            first = queue.pop_ready(10.002)
            self.assertEqual(first[0], 'a')
            self.assertEqual(first[1], list(range(40)))
            self.assertEqual(first[2]['q'], statistics.mean(range(9, 41)))
            self.assertEqual(queue.pop_ready(10.002)[:2], ('b', ['independent']))
            for samples in range(1, 11):
                queue.record_success('a', samples)
            queue.add('a', 'new', 20.0)
            nextBatch = queue.pop_ready(20.1)
            self.assertEqual(nextBatch[1], ['new'])
            self.assertEqual(nextBatch[2]['b'], statistics.mean(range(3, 11)))
            self.assertEqual(nextBatch[2]['q'], statistics.mean([*range(10, 41), 1]))
            queue.add('a', 'release', 30.0)
            self.assertEqual(queue.cancel('a', forget=True), ['release'])
            self.assertEqual(queue.waiting_count(), 0)
            self.assertIsNone(queue.next_deadline())
            queue.record_success('a', 100)  # Released models must not be recreated.
            queue.add('a', 'reload', 40.0)
            reloaded = queue.pop_ready(40.0)
            self.assertEqual(reloaded[2]['q'], 1)
            self.assertEqual(reloaded[2]['b'], 1)
            with self.assertRaises(ValueError):
                queue.add('a', 'out-of-order', 39.0)
        finally:
            queue.close()

    def test_queue_policy_batch_growth_reduces_wait_and_bounds_backlog(self):
        import queue as queues
        from common.neural_networks.inference_service import QueueBatchQueue
        queue = QueueBatchQueue(queueWindow=2, batchWindow=2, batchWeight=2, maxWait_ms=40, maxsize=3)
        try:
            queue.add('a', 'warm0', 1.0)
            queue.add('a', 'warm1', 1.001)
            queue.pop_ready(1.002)
            queue.record_success('a', 1)
            queue.add('a', 'pending', 2.0)
            before = queue.next_deadline()
            queue.record_success('a', 9)
            after = queue.next_deadline()
            self.assertLess(after, before)
            self.assertLessEqual(after, 2.040)
            queue.add('b', 'other', 2.001)
            self.assertEqual(queue.pop_ready(2.001)[:2], ('b', ['other']))
            self.assertEqual(queue.pop_ready(3.0)[1], ['pending'])
            # Capacity failures cannot insert phantom waiting requests.
            for index in range(3):
                queue.add('a', index, 4.0 + index * .001)
            with self.assertRaises(queues.Full):
                queue.add('a', 'overflow', 4.003)
            self.assertEqual(queue.waiting_count(), 3)
            batch = queue.pop_ready(5.0)
            self.assertEqual(batch[1], [0, 1, 2])
            self.assertLessEqual(batch[2]['deadline_ms'], 40)
            self.assertGreater(batch[2]['wait_ms'], 40)
            queue.close()
            self.assertEqual(queue.waiting_count(), 0)
            self.assertIsNone(queue.pop_ready(6.0))
        finally:
            queue.close()

    def test_batch_mode_aliases_and_nondefault_parameters(self):
        from common.neural_networks.inference_service import AdaptiveBatchQueue, InferenceService, QueueBatchQueue
        project = Path(__file__).resolve().parents[2]
        settings = {'IMMEDIATE': {}, 'FIXED': {'period_ms': 17},
                    'EXTENSIVE': {'idle_ms': 3, 'maxWait_ms': 12},
                    'DYNAMIC': {'queueWindow': 2, 'batchWindow': 2, 'batchWeight': 2, 'maxWait_ms': 40}}
        services = []
        try:
            for mode in ('FIXED', 'IMMEDIATE', 'EXTENSIVE', 'DYNAMIC'):
                service = InferenceService(project, period_ms=100, batch_mode=mode, batch_settings=settings)
                services.append(service)
                self.assertEqual(service.stats()['batch_mode'], mode)
                self.assertEqual(service.stats()['batch_settings'], settings[mode])
                self.assertEqual(service.period_ms, 0 if mode == 'IMMEDIATE' else 17)
                self.assertEqual(service.adaptive, mode == 'EXTENSIVE')
                self.assertFalse(service.stats()['alive'])
                for field in ('batch_queue_q', 'batch_queue_b', 'batch_target_ms',
                              'batch_queue_deadline_ms', 'batch_queue_wait_ms', 'batch_queue_initial_zero'):
                    self.assertEqual(service.stats()[field], [])
            for period, adaptive, expected in ((100, False, 'FIXED'), (0, False, 'IMMEDIATE'), (100, True, 'EXTENSIVE')):
                service = InferenceService(project, period_ms=period, adaptive=adaptive)
                services.append(service)
                self.assertEqual(service.stats()['batch_mode'], expected)
                self.assertEqual(service.period_ms, period)
            legacySettings = {'IMMEDIATE': {}, 'FIXED': {'period_ms': 17},
                              'ADAPTIVE': settings['EXTENSIVE'], 'QUEUE': settings['DYNAMIC']}
            for legacy, canonical in (('ADAPTIVE', 'EXTENSIVE'), ('QUEUE', 'DYNAMIC')):
                service = InferenceService(project, batch_mode=legacy, batch_settings=legacySettings)
                services.append(service)
                self.assertEqual(service.stats()['batch_mode'], canonical)
                self.assertEqual(service.batch_settings, settings)
            with self.assertRaises(ValueError):
                InferenceService(project, batch_mode='UNKNOWN')
            adaptive = AdaptiveBatchQueue(**settings['EXTENSIVE'])
            adaptive.add('a', 'a0', 10.0)
            self.assertAlmostEqual(adaptive.next_deadline(), 10.003)
            for index in range(1, 6):
                adaptive.add('a', index, 10.0 + index * .002)
            self.assertAlmostEqual(adaptive.next_deadline(), 10.012)
            self.assertEqual(adaptive.pop_ready(10.013)[1], ['a0', 1, 2, 3, 4, 5])
            queue = QueueBatchQueue(**settings['DYNAMIC'])
            try:
                queue.add('a', 'x', 20.0)
                queue.add('a', 'y', 20.001)
                queue.pop_ready(20.002)
                queue.record_success('a', 4)
                queue.add('a', 'z', 21.0)
                result = queue.pop_ready(21.1)[2]
                self.assertEqual(result['q'], 1.5)
                self.assertEqual(result['b'], 4)
                self.assertAlmostEqual(result['target_ms'], 40 * .5 / (.5 + 2 * 4))
            finally:
                queue.close()
        finally:
            for service in services:
                service.close()

    def test_adaptive_batch_queue_deadlines_order_and_completeness(self):
        from common.neural_networks.inference_service import AdaptiveBatchQueue

        queue = AdaptiveBatchQueue()
        queue.add('model-a', 'a0', 10.000)
        self.assertAlmostEqual(queue.next_deadline(), 10.010)
        queue.add('model-a', 'a1', 10.006)
        self.assertAlmostEqual(queue.next_deadline(), 10.016)
        queue.add('model-b', 'b0', 10.007)
        # Another model's traffic cannot keep model-a's quiet window open.
        self.assertAlmostEqual(queue.next_deadline(), 10.016)
        self.assertIsNone(queue.pop_ready(10.015999))
        self.assertEqual(queue.pop_ready(10.016001), ('model-a', ['a0', 'a1']))
        self.assertEqual(queue.pop_ready(10.017001), ('model-b', ['b0']))
        self.assertIsNone(queue.pop_ready(10.100))

        # Repeated same-model arrivals extend the quiet window, but never past
        # 100ms from that model's first arrival.
        cappedItems = []
        for index in range(13):
            item = 'c' + str(index)
            cappedItems.append(item)
            queue.add('capped-model', item, 20.000 + index * 0.008)
            self.assertAlmostEqual(queue.next_deadline(), min(20.100, 20.010 + index * 0.008))
        queue.add('capped-model', 'c13', 20.099)
        cappedItems.append('c13')
        self.assertAlmostEqual(queue.next_deadline(), 20.100)
        self.assertIsNone(queue.pop_ready(20.099999))
        self.assertEqual(queue.pop_ready(20.100001), ('capped-model', cappedItems))

        # Arrivals after a batch deadline start a fresh batch; every item is
        # returned once and in arrival order.
        queue.add('late-model', 'old', 30.000)
        queue.add('late-model', 'new', 30.011)
        self.assertEqual(queue.pop_ready(30.010001), ('late-model', ['old']))
        self.assertEqual(queue.pop_ready(30.021001), ('late-model', ['new']))
        self.assertIsNone(queue.pop_ready(30.100))

    def test_adaptive_service_option_is_explicit_and_fixed_mode_default_is_compatible(self):
        from common.neural_networks.inference_service import InferenceService

        # Constructor compatibility is checked without starting any service process.
        project = Path(__file__).resolve().parents[2]
        fixed = InferenceService(project, period_ms=100)
        adaptive = InferenceService(project, period_ms=100, adaptive=True)
        try:
            self.assertFalse(fixed.adaptive)
            self.assertTrue(adaptive.adaptive)
            self.assertEqual(fixed.period_ms, adaptive.period_ms)
            self.assertFalse(fixed.stats()['alive'])
            self.assertFalse(adaptive.stats()['alive'])
        finally:
            fixed.close()
            adaptive.close()

    @unittest.skipIf(os.environ.get('ATM_SERVICE_BENCH') == '1', 'Lifecycle smoke runs separately from benchmark')
    def test_lifecycle_and_owner_isolation(self):
        from concurrent.futures import ThreadPoolExecutor
        from common.neural_networks.inference import createModel
        from common.neural_networks.inference_service import InferenceClient, InferenceService, InferenceServiceError
        from safetensors.torch import save_file
        torch = _configureTorch()
        code = 'SERVICE_LIFECYCLE'
        metadata = {'formatVersion': 2, 'analysisScope': 'combined', 'minInterval': 0,
                    'neuralNetworkType': 'MLP', 'nKlines': 3, 'hiddenSize': 16,
                    'device': 'cpu', 'neuralNetworkCode': code,
                    'inputs': [{'source': 'raw', 'target': 'kline', 'field': field, 'normalization': 'none'}
                               for field in ('closePrice', 'volBase')]}
        source = createModel(metadata).eval()

        def reference(tensor):
            with torch.inference_mode():
                return source(tensor.unsqueeze(0))[0].detach().clone()

        with TemporaryDirectory(prefix='neural_inference_', dir=Path(__file__).parent) as project:
            directory = Path(project) / 'sys' / 'data' / 'common' / 'neural-networks'
            directory.mkdir(parents=True)
            save_file(source.state_dict(), str(directory / (code + '.safetensors')),
                      metadata={'metadata': json.dumps(metadata)})
            service = InferenceService(project, period_ms=100)
            client = InferenceClient(service.endpoint(0))
            executor = ThreadPoolExecutor(max_workers=2)

            def awaitResults(futures):
                deadline = time.monotonic() + 30
                while not all(future.done() for future in futures):
                    service.poll()
                    if time.monotonic() >= deadline:
                        self.fail('Lifecycle smoke request timed out')
                    time.sleep(.01)
                return [future.result() for future in futures]

            def pair(first, second, left, right):
                # Dispatch early in a common 100ms scheduler period so thread
                # scheduling around a boundary cannot split a valid batch.
                time.sleep((.01 - time.monotonic() % .1) % .1)
                outputs = awaitResults([executor.submit(first.forward, left), executor.submit(second.forward, right)])
                torch.testing.assert_close(outputs[0], reference(left), rtol=2e-4, atol=2e-5)
                torch.testing.assert_close(outputs[1], reference(right), rtol=2e-4, atol=2e-5)
                self.assertGreater(abs(outputs[0].item() - outputs[1].item()), 1e-7,
                                   'Distinct owners must return their own nonconstant result')

            try:
                self.assertFalse(service.stats()['alive'])
                self.assertFalse(service.poll(), 'An unused service must remain lazy')
                # The client issues genuine IPC demand before poll creates the
                # service; no explicit start call is made in this test.
                first, version = awaitResults([executor.submit(client.load, code, 'CA_FIRST')])[0]
                self.assertEqual(version, 2)
                self.assertTrue(service.stats()['alive'])
                second, secondVersion = awaitResults([executor.submit(client.load, code, 'CA_SECOND')])[0]
                self.assertEqual(secondVersion, 2)
                self.assertEqual(service.stats()['models'], 1)
                left = torch.zeros((3, 2), dtype=torch.float32)
                right = torch.ones((3, 2), dtype=torch.float32)
                before = service.stats()
                pair(first, second, left, right)
                initial = service.stats()
                self.assertEqual(initial['batches'] - before['batches'], 1,
                                 'The two simultaneous owners must execute as one 100ms batch')
                self.assertEqual(initial['forwarded_samples'] - before['forwarded_samples'], 2)
                self.assertEqual(initial['last_batch_size'], 2)
                self.assertEqual(initial['tensor_bytes_transferred'] - before['tensor_bytes_transferred'],
                                 left.numel() * left.element_size() * 2)
                left[0, 0] = .5
                right[2, 1] = 1.5
                pair(first, second, left, right)
                sparse = service.stats()
                # Each patch transfers one uint32 position and one float32 value.
                self.assertEqual(sparse['tensor_bytes_transferred'] - initial['tensor_bytes_transferred'], 16)
                self.assertEqual(sparse['batches'] - initial['batches'], 1)

                # Controlled child exit uses the service's normal loop shutdown
                # flag, without closing the supervisor or terminating a process.
                # These are exclusively test-owned offline service instances.
                previousPid = sparse['pid']
                previousGeneration = sparse['generation']
                service._active.value = False
                service._process.join(5)
                self.assertFalse(service._process.is_alive(), 'Controlled service exit failed')
                recoveryDeadline = time.monotonic() + 30
                while True:
                    service.poll()
                    beforeRecovery = service.stats()
                    if (beforeRecovery['alive'] and beforeRecovery['pid'] != previousPid
                            and beforeRecovery['generation'] > previousGeneration):
                        break
                    if time.monotonic() >= recoveryDeadline:
                        self.fail('poll did not recover the exited service within 30 seconds')
                    time.sleep(.01)
                # Reuse the original live proxy objects: automatic reload must
                # restore both owner state and complete input tensors.
                pair(first, second, left, right)
                recovered = service.stats()
                self.assertEqual(recovered['models'], 1)
                self.assertEqual(recovered['tensor_bytes_transferred'] - beforeRecovery['tensor_bytes_transferred'],
                                 left.numel() * left.element_size() * 2)
                client.release('CA_FIRST')
                with self.assertRaisesRegex(InferenceServiceError, 'released'):
                    first.forward(left)
                self.assertEqual(service.stats()['models'], 1)
                right[0, 1] = 2
                output = awaitResults([executor.submit(second.forward, right)])[0]
                torch.testing.assert_close(output, reference(right), rtol=2e-4, atol=2e-5)
                client.release('CA_SECOND')
                self.assertEqual(service.stats()['models'], 0)
                with self.assertRaisesRegex(InferenceServiceError, 'released'):
                    second.forward(right)
                print('INFERENCE_SERVICE_SMOKE_JSON=' + json.dumps({
                    'lazy_start': True, 'period_ms': 100, 'owner_isolation': True,
                    'batched_requests': initial['last_batch_size'], 'initial_tensor_bytes': 48,
                    'sparse_tensor_bytes': 16, 'service_reloaded_with_same_proxies': True,
                    'stale_released_proxies_rejected': True, 'initial_pid': previousPid,
                    'recovered_pid': recovered['pid']}, sort_keys=True), flush=True)
            finally:
                client.close()
                executor.shutdown(wait=True, cancel_futures=True)
                finalPid = service.stats()['pid']
                service.close()
                service.close()
                if finalPid:
                    import psutil
                    self.assertFalse(psutil.pid_exists(finalPid), 'Lifecycle service did not close')

    def test_service(self):
        benchmark = os.environ.get('ATM_SERVICE_BENCH') == '1'
        kind = os.environ.get('ATM_BENCH_MODEL', 'MLP').upper() if benchmark else 'MLP'
        device = os.environ.get('ATM_BENCH_DEVICE', 'cpu') if benchmark else 'cpu'
        mode = os.environ.get('ATM_SERVICE_BENCH_MODE', 'compare') if benchmark else 'service'
        clients = int(os.environ.get('ATM_SERVICE_BENCH_CLIENTS', '2')) if benchmark else 2
        samples = int(os.environ.get('ATM_SERVICE_BENCH_SAMPLES', '4')) if benchmark else 2
        periods = [int(value) for value in os.environ.get('ATM_SERVICE_BENCH_PERIODS', '100').split(',')] if benchmark else [0]
        self.assertIn(kind, ('MLP', 'CNN', 'RNN'))
        self.assertIn(device, ('cpu', 'cuda'))
        self.assertIn(mode, ('local', 'service', 'compare'))
        self.assertIn(clients, (2, 3, 10))
        self.assertGreaterEqual(samples, 2)
        self.assertTrue(periods and all(value in (0, 10, 50, 100) for value in periods))
        torch = _configureTorch()
        if device == 'cuda':
            self.assertTrue(torch.cuda.is_available(), 'CUDA requested but unavailable')
        from common.neural_networks.inference import createModel
        from common.neural_networks.features import buildInputTensor
        from safetensors.torch import save_file
        timestamp, inputs, aggregated = _features()
        hidden = ({'MLP': 833, 'CNN': 27716,
                   'RNN': min(range(4700, 5001), key=lambda h: abs(4 * (h*h + 303*h + 1) - 100000000))}[kind]
                  if benchmark else 32)
        code = 'SERVICE_BENCH_' + kind
        metadata = {'formatVersion': 2, 'analysisScope': 'combined', 'minInterval': 0,
                    'neuralNetworkType': kind, 'nKlines': 100, 'hiddenSize': hidden,
                    'inputs': inputs, 'device': device, 'neuralNetworkCode': code}
        source = createModel(metadata).eval()
        parameterBytes = sum(p.numel() * p.element_size() for p in source.parameters())
        references = []
        with torch.inference_mode():
            for step in range(samples + 2):
                _change(aggregated, step)
                tensor = buildInputTensor(inputs, 100, timestamp, {}, aggregated)
                references.append(source(tensor.unsqueeze(0)).item())
        del tensor, aggregated
        self.assertTrue(all(math.isfinite(value) for value in references))
        changes = [abs(right - left) for left, right in zip(references, references[1:])]
        self.assertGreater(min(changes), 1e-7, 'Changed inputs must produce measurable nonconstant outputs')
        # This directory convention is shared with test_neural_inference.
        # No configuration, database, logs, or non-safetensors files are made.
        with TemporaryDirectory(prefix='neural_inference_', dir=Path(__file__).parent) as project:
            directory = Path(project) / 'sys' / 'data' / 'common' / 'neural-networks'
            directory.mkdir(parents=True)
            save_file(source.state_dict(), str(directory / (code + '.safetensors')),
                      metadata={'metadata': json.dumps(metadata)})
            del source
            gc.collect()
            cases = [('local', None)] if mode in ('local', 'compare') else []
            if mode in ('service', 'compare'):
                cases.extend(('service', period) for period in periods)
            for case, period in cases:
                result = self._runCase(project, code, case, period, device, clients, samples, references,
                                       smoke=not benchmark)
                result.update(model=kind, device=device, seed=1729, torch_version=torch.__version__,
                              client_threads=1, client_interop_threads=1, hidden_size=hidden,
                              parameter_bytes=parameterBytes, target_parameter_bytes=100000000 if benchmark else None,
                              input_shape=[100, 300], reference_outputs=references,
                              minimum_reference_output_change=min(changes), warmups_per_client=1,
                              samples_per_client=samples, clients=clients,
                              memory_unit='bytes', model_fixture='temporary_safetensors_only',
                              latency_boundary='features ready through CPU response, including IPC and batch wait',
                              input_changes='75 forming-row unnormalized cells per request; all 30000 values supplied',
                              benchmark=benchmark)
                print('INFERENCE_SERVICE_BENCHMARK_JSON=' + json.dumps(result, sort_keys=True), flush=True)

    def _runCase(self, project, code, case, period, device, clients, samples, references, smoke):
        context = multiprocessing.get_context('spawn')
        service = None
        processes, connections = [], []
        snapshots, stages = {}, {}
        timeout = float(os.environ.get('ATM_SERVICE_BENCH_TIMEOUT', '90'))
        peak = {'rss_bytes': 0, 'private_bytes': 0}
        stats = {}
        started = time.perf_counter()
        try:
            if case == 'service':
                from common.neural_networks.inference_service import InferenceService
                service = InferenceService(project, period_ms=period)
                service.start()
            serviceStartup = (time.perf_counter() - started) * 1000
            for index in range(clients):
                parent, child = context.Pipe()
                process = context.Process(target=_clientWorker,
                    args=(child, project, code, service.endpoint(index) if service else None,
                          device, samples, references, smoke), name='InferenceBenchAnalyzer' + str(index))
                process.start()
                child.close()
                processes.append(process)
                connections.append(parent)

            def snapshot():
                nonlocal stats
                if service is not None:
                    service.poll()
                    stats = service.stats()
                pids = [process.pid for process in processes]
                if service is not None and stats.get('pid'):
                    pids.append(stats['pid'])
                members = [_memory(pid) for pid in set(pids)]
                total = {'rss_bytes': sum(item['rss_bytes'] for item in members),
                         'private_bytes': sum(item['private_bytes'] or 0 for item in members),
                         'processes': members}
                peak['rss_bytes'] = max(peak['rss_bytes'], total['rss_bytes'])
                peak['private_bytes'] = max(peak['private_bytes'], total['private_bytes'])
                return total

            def collect(stage):
                found = {}
                deadline = time.perf_counter() + timeout
                while len(found) < clients:
                    snapshot()
                    for index, connection in enumerate(connections):
                        if index in found:
                            continue
                        if connection.poll():
                            value = connection.recv()
                            if value['stage'] == 'error':
                                self.fail(value['traceback'])
                            self.assertEqual(value['stage'], stage)
                            found[index] = value
                        elif not processes[index].is_alive():
                            self.fail('Analyzer client exited without reporting ' + stage)
                    if time.perf_counter() >= deadline:
                        self.fail('Timeout waiting for Analyzer stage ' + stage)
                    time.sleep(.01)
                stages[stage] = [found[index] for index in range(clients)]
                snapshots[stage] = {'memory': snapshot(), 'service_stats': dict(stats)}

            collect('ready')
            for stage, command in (('cold', 'cold'), ('warm', 'warm'), ('done', 'measure')):
                for connection in connections:
                    connection.send(command)
                if stage == 'done':
                    peak = {'rss_bytes': 0, 'private_bytes': 0}
                collect(stage)
            allSamples = [value for result in stages['done'] for value in result['timings']['samples_ms']]
            first = min(result['measurement_start_ns'] for result in stages['done'])
            last = max(result['measurement_end_ns'] for result in stages['done'])
            self.assertGreater(last, first)
            cudaTotals = {}
            for stage, values in stages.items():
                serviceStats = snapshots[stage]['service_stats']
                cudaTotals[stage] = {
                    'cuda_allocated_bytes': sum(value['cuda_allocated_bytes'] for value in values)
                        + serviceStats.get('vram_allocated_bytes', 0),
                    'cuda_reserved_bytes': sum(value['cuda_reserved_bytes'] for value in values)
                        + serviceStats.get('vram_reserved_bytes', 0)}
            serviceDeltas = {}
            for previous, current in (('ready', 'cold'), ('cold', 'warm'), ('warm', 'done')):
                before = snapshots[previous]['service_stats']
                after = snapshots[current]['service_stats']
                serviceDeltas[current] = {
                    name: after.get(name, 0) - before.get(name, 0)
                    for name in ('tensor_bytes_transferred', 'batches', 'forwarded_samples', 'inference_seconds')}
            result = {'mode': case, 'period_ms': period, 'service_startup_ms': serviceStartup,
                      'load_ms_per_client': [value['load_ms'] for value in stages['ready']],
                      'cold_latency_ms_per_client': [value['latency_ms'] for value in stages['cold']],
                      'latency': _summary(allSamples), 'clients_results': stages['done'],
                      'throughput_requests_per_second': clients * samples / ((last - first) / 1e9),
                      'throughput_window_ms': (last - first) / 1e6,
                      'throughput_includes_off_clock_feature_build_and_validation': False,
                      'feature_preparation_and_validation_ms_per_client':
                          [value['feature_preparation_and_validation_ms'] for value in stages['warm']],
                      'memory_snapshots': snapshots, 'steady_sampled_peak': peak,
                      'memory_sample_interval_ms': 10, 'cuda_sum_clients_and_service': cudaTotals,
                      'service_phase_counter_deltas': serviceDeltas,
                      'full_input_tensor_bytes_per_client': 100 * 300 * 4,
                      'changed_cells_per_request': 75,
                      'coordinator_memory_excluded_from_totals': _memory(os.getpid()),
                      'service_stats_final': stats,
                      'ipc_timing_note': 'Forward latency includes IPC; service inference_seconds is separately reported. Subtracting averages is not an isolated IPC measurement.'}
            for connection in connections:
                connection.send('close')
            for process in processes:
                process.join(timeout)
                self.assertFalse(process.is_alive(), 'Analyzer process did not close')
                self.assertEqual(process.exitcode, 0)
            return result
        finally:
            for connection in connections:
                connection.close()
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                process.close()
            if service is not None:
                pid = stats.get('pid')
                service.close()
                if pid:
                    import psutil
                    self.assertFalse(psutil.pid_exists(pid), 'Inference service process remained alive after close')
