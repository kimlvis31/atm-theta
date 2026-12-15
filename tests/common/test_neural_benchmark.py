"""Opt-in, offline, one-model-per-process benchmark of real inference paths."""
import gc
import json
import math
import os
import statistics
import threading
import time
import unittest


class NeuralBenchmarkTests(unittest.TestCase):
    def testBenchmark(self):
        import numpy as np
        import psutil
        import torch
        from common import auxiliaries
        from common.market_analysis.combined_analysis import CombinedAnalysis
        from common.neural_networks.features import InputTensorCache, buildInputTensor, evaluateNNA
        from common.neural_networks.inference import createModel, createInferenceModel

        kind = os.environ.get('ATM_BENCH_MODEL', 'MLP').upper()
        device = os.environ.get('ATM_BENCH_DEVICE', 'cpu')
        self.assertIn(kind, ('MLP', 'CNN', 'RNN'))
        self.assertIn(device, ('cpu', 'cuda'))
        if device == 'cuda':
            self.assertTrue(torch.cuda.is_available(), 'CUDA requested but unavailable')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.manual_seed(1729)
        np.random.seed(1729)
        process = psutil.Process()

        def memory():
            info = process.memory_info()
            result = {'rss': info.rss, 'private': getattr(info, 'private', None),
                      'process_lifetime_peak_rss': getattr(info, 'peak_wset', None)}
            if device == 'cuda':
                result.update(cuda_allocated=torch.cuda.memory_allocated(),
                              cuda_reserved=torch.cuda.memory_reserved(),
                              cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                              cuda_peak_reserved=torch.cuda.max_memory_reserved())
            return result

        def sync():
            if device == 'cuda':
                torch.cuda.synchronize()

        before_cuda = memory()
        cuda_info = None
        if device == 'cuda':
            # mem_get_info itself initializes the runtime; report this explicitly.
            free_before, total = torch.cuda.mem_get_info()
            torch.empty(1, device='cuda')
            sync()
            free_after, _ = torch.cuda.mem_get_info()
            cuda_info = {'free_after_runtime_init': free_before, 'total': total,
                         'free_after_first_tensor': free_after,
                         'initialization_free_delta': free_before - free_after}
        baseline = memory()
        timestamp = 1797292800
        inputs, aggregated, parameters, expected = [], {}, {}, []
        norms = ('minmax', 'zscore', 'maxabs', 'none')
        for interval in range(15):
            current = auxiliaries.getNextIntervalTickTimestamp(intervalID=interval, timestamp=timestamp, nTicks=0)
            ticks = list(reversed(auxiliaries.getTimestampList_byNTicks(intervalID=interval, timestamp=current, nTicks=100)))
            history = {tick: {} for tick in ticks}
            for field in range(20):
                index = interval * 20 + field
                name = 'value' + str(field)
                normalization = norms[index % 4]
                inputs.append({'source': 'analysis', 'target': 'TREND_0', 'field': name,
                               'intervalID': interval, 'normalization': normalization})
                values = np.array([0.2 + index * 0.001 + 0.15 * math.sin(row * 0.09 + index * 0.13)
                                   + row * 0.0002 for row in range(100)], dtype=np.float64)
                for tick, value in zip(ticks, values):
                    history[tick][name] = float(value)
                if normalization == 'minmax': values = (values - values.min()) / (values.max() - values.min())
                elif normalization == 'zscore': values = (values - values.mean()) / values.std()
                elif normalization == 'maxabs': values = values / np.abs(values).max()
                expected.append(values)
            aggregated[interval] = {'TREND_0': history}
            parameters[interval] = {'TREND_0': {}}
        hidden = {'MLP': 833, 'CNN': 27716,
                  'RNN': min(range(4700, 5001), key=lambda h: abs(4 * (h*h + 303*h + 1) - 100000000))}[kind]
        metadata = {'formatVersion': 2, 'analysisScope': 'combined', 'minInterval': 0,
                    'neuralNetworkType': kind, 'nKlines': 100, 'hiddenSize': hidden, 'inputs': inputs}
        before_model = memory()
        source = createModel(metadata).eval()
        tensor = buildInputTensor(inputs, 100, timestamp, {}, aggregated)
        self.assertIsNotNone(tensor)
        torch.testing.assert_close(tensor, torch.tensor(np.stack(expected, axis=1), dtype=torch.float32), rtol=1e-5, atol=1e-6)
        with torch.inference_mode():
            reference = source(tensor.unsqueeze(0)).detach().clone()
        parameter_count = sum(p.numel() for p in source.parameters())
        parameter_bytes = sum(p.numel() * p.element_size() for p in source.parameters())
        wrapper = createInferenceModel({**metadata, 'stateDict': source.state_dict()}, device=device)
        del source, expected
        gc.collect()
        sync()
        loaded = memory()
        actual = wrapper._InferenceModel__model
        resident = tensor.unsqueeze(0).to(device)
        with torch.inference_mode():
            result = actual(resident).cpu()
        torch.testing.assert_close(result, reference, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(wrapper.forward(tensor).cpu(), reference[0], rtol=2e-4, atol=2e-5)
        engine = CombinedAnalysis({'BENCH_0': {'analysisType': 'NNA', 'nnCode': 'MODEL', 'alpha': 0.5, 'beta': 2}},
                                  parameters, {'MODEL': wrapper}, {})
        mutation_tick = max(aggregated[0]['TREND_0'])
        calls = 0

        def full():
            nonlocal calls
            calls += 1
            aggregated[0]['TREND_0'][mutation_tick]['value0'] += 0.0001
            value = engine.update(timestamp, float(calls), {}, aggregated)['combined_BENCH_0_NNA']
            self.assertIsNotNone(value)
            self.assertFalse(engine.errors)
            self.assertEqual(engine._nodes['BENCH_0']['last'], float(calls))
            return value

        def pure():
            with torch.inference_mode():
                return actual(resident)

        if os.environ.get('ATM_BENCH_COMPARE') == '1':
            self.compareOriginal(engine, parameters, wrapper, aggregated, timestamp, sync, pure, kind, device)
            return

        operations = {'input_build': lambda: buildInputTensor(inputs, 100, timestamp, {}, aggregated),
                      'host_to_device': lambda: tensor.to(device), 'pure_forward': pure,
                      'wrapper_forward': lambda: wrapper.forward(tensor),
                      'evaluate_nna': lambda: evaluateNNA(wrapper, timestamp, {}, aggregated, {}, 0.5, 2),
                      'full_combined_update_changed_input': full}
        # Fresh scheduler path includes a real changed input and actual first execution.
        sync()
        start = time.perf_counter_ns()
        fresh_score = full()
        sync()
        fresh_ms = (time.perf_counter_ns() - start) / 1e6
        first_execution_memory = memory()
        changed_tensor = buildInputTensor(inputs, 100, timestamp, {}, aggregated)
        self.assertFalse(torch.equal(tensor, changed_tensor))
        del changed_tensor
        for operation in operations.values():
            for _ in range(4): operation()
        sync()
        warmed = memory()
        if device == 'cuda': torch.cuda.reset_peak_memory_stats()
        peak = {'rss': warmed['rss'], 'private': warmed['private']}
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                info = process.memory_info()
                peak['rss'] = max(peak['rss'], info.rss)
                private = getattr(info, 'private', None)
                if private is not None: peak['private'] = max(peak['private'] or 0, private)
                stop.wait(0.002)

        collector = threading.Thread(target=sample, daemon=True)
        collector.start()
        timings = {}
        try:
            for name, operation in operations.items():
                measurements = []
                for _ in range(20):
                    sync()
                    start = time.perf_counter_ns()
                    output = operation()
                    sync()
                    measurements.append((time.perf_counter_ns() - start) / 1e6)
                    del output
                timings[name] = {'count': len(measurements), 'median_ms': statistics.median(measurements),
                                 'mean_ms': statistics.mean(measurements),
                                 'p95_ms': float(np.percentile(measurements, 95))}
        finally:
            stop.set()
            collector.join()
        final = memory()
        self.assertEqual(len(engine.results['BENCH_0']), 1)
        direct_score = evaluateNNA(wrapper, timestamp, {}, aggregated, {}, 0.5, 2)
        self.assertAlmostEqual(next(iter(engine.results['BENCH_0'].values()))['NNA'], direct_score, places=5)

        # Keep the original timing and memory window intact. Sample the new
        # framework path separately, validating against a full rebuild off-clock.
        full_update_count = calls
        cache = InputTensorCache(inputs, 100, stableRows = True)
        cache.build(timestamp, {}, aggregated, {})
        intervals = {i: max(data['TREND_0']) for i, data in aggregated.items()}
        reference_checks = 0
        for case in ('forming', 'unchanged', 'new_minute'):
            update_times, tensor_times = [], []
            for sample in range(24):
                if case == 'new_minute':
                    timestamp += 60
                for i, data in aggregated.items():
                    tick = auxiliaries.getNextIntervalTickTimestamp(intervalID=i, timestamp=timestamp, nTicks=0)
                    series = data['TREND_0']
                    if tick != intervals[i]:
                        series[tick] = {name: value + 0.001 for name, value in series[intervals[i]].items()}
                        del series[min(series)]
                        intervals[i] = tick
                    elif case == 'forming' and i == 0:
                        series[tick] = dict(series[tick], value0=series[tick]['value0'] + 0.0001)
                previous = engine._nodes['BENCH_0']['last']
                calls += 1
                sync()
                start = time.perf_counter_ns()
                score = engine.update(timestamp, float(calls), {}, aggregated, updatedIntervals=intervals)['combined_BENCH_0_NNA']
                sync()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                start = time.perf_counter_ns()
                cached = cache.build(timestamp, {}, aggregated, {})
                tensor_ms = (time.perf_counter_ns() - start) / 1e6
                self.assertFalse(engine.errors)
                self.assertEqual(engine._nodes['BENCH_0']['last'], previous if case == 'unchanged' else float(calls))
                rebuilt = buildInputTensor(inputs, 100, timestamp, {}, aggregated)
                torch.testing.assert_close(cached, rebuilt, rtol=0, atol=0)
                self.assertEqual(score, evaluateNNA(wrapper, timestamp, {}, aggregated, {}, 0.5, 2))
                reference_checks += 1
                if sample >= 4:
                    update_times.append(elapsed)
                    tensor_times.append(tensor_ms)
            for prefix, samples in (('framework_', update_times), ('tensor_update_', tensor_times)):
                timings[prefix + case] = {'count': len(samples), 'median_ms': statistics.median(samples),
                                          'mean_ms': statistics.mean(samples),
                                          'p95_ms': float(np.percentile(samples, 95))}
        print('NEURAL_BENCHMARK_JSON=' + json.dumps({
            'model': kind, 'device': device, 'seed': 1729, 'torch_version': torch.__version__,
            'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'hidden_size': hidden, 'parameter_count': parameter_count, 'parameter_bytes': parameter_bytes,
            'target_parameter_bytes': 100000000, 'input_shape': list(tensor.shape), 'dtype': str(tensor.dtype),
            'distinct_inputs': len(inputs), 'timeframes': 15, 'warmups_per_operation': 4,
            'fresh_full_update_ms': fresh_ms, 'fresh_score': fresh_score, 'reference_output': reference.item(),
            'verified_output': result.item(), 'full_update_execution_count': full_update_count,
            'framework_reference_checks': reference_checks,
            'memory_unit': 'bytes', 'memory_before_cuda': before_cuda, 'memory_baseline': baseline,
            'memory_before_model': before_model, 'memory_loaded_source_deleted': loaded,
            'memory_warmed': warmed, 'memory_final': final, 'steady_sampled_peak': peak,
            'memory_after_first_full_execution': first_execution_memory,
            'memory_sample_interval_ms': 2, 'cuda_memory': cuda_info,
            'cuda_device_name': torch.cuda.get_device_name() if device == 'cuda' else None,
            'timings': timings}, sort_keys=True), flush=True)

    def compareOriginal(self, engine, parameters, wrapper, aggregated, timestamp, sync, pure, kind, device):
        """Run the pinned original and current engine on one model and the same changing input."""
        from pathlib import Path
        from types import ModuleType
        import subprocess
        import sys
        import numpy as np
        revision = '2d09db8321a7f72139701ecf3fbcf4cb39e0b470'
        root = Path(__file__).resolve().parents[2]

        def original(name):
            path = 'src/' + name.replace('.', '/') + '.py'
            source = subprocess.check_output(['git', '--no-replace-objects', 'show', revision + ':' + path], cwd=root)
            module = ModuleType(name)
            exec(compile(source, revision + ':' + path, 'exec'), module.__dict__)
            return module

        feature_name = 'common.neural_networks.features'
        current_features = sys.modules[feature_name]
        old_features = original(feature_name)
        old_engine = original('common.market_analysis.combined_analysis').CombinedAnalysis(
            {'BENCH_0': {'analysisType': 'NNA', 'nnCode': 'MODEL', 'alpha': 0.5, 'beta': 2}},
            parameters, {'MODEL': wrapper}, {})
        intervals = {i: max(data['TREND_0']) for i, data in aggregated.items()}
        history = aggregated[0]['TREND_0']
        timings = {key: [] for key in ('before', 'after', 'pure_before', 'pure_after')}
        for index in range(24):
            history[intervals[0]]['value0'] += 0.0001
            scores = {}
            for label in (('before', 'after') if index % 2 == 0 else ('after', 'before')):
                previous = label == 'before'
                target = old_engine if previous else engine
                kwargs = {} if previous else {'updatedIntervals': intervals}
                # Each engine lazily imports its own original feature functions.
                sys.modules[feature_name] = old_features if previous else current_features
                try:
                    sync()
                    start = time.perf_counter_ns()
                    output = pure()
                    sync()
                    inference = (time.perf_counter_ns() - start) / 1e6
                    del output
                    start = time.perf_counter_ns()
                    scores[label] = target.update(timestamp, float(index + 1), {}, aggregated, **kwargs)['combined_BENCH_0_NNA']
                    sync()
                    duration = (time.perf_counter_ns() - start) / 1e6
                finally:
                    sys.modules[feature_name] = current_features
                self.assertFalse(target.errors)
                self.assertIsNotNone(scores[label])
                self.assertEqual(target._nodes['BENCH_0']['last'], float(index + 1))
                if index >= 4:
                    timings[label].append(duration)
                    timings['pure_' + label].append(inference)
            self.assertEqual(scores['before'], scores['after'])
        summary = {key: {'median_ms': statistics.median(values), 'p95_ms': float(np.percentile(values, 95)),
                         'samples_ms': values} for key, values in timings.items()}
        print('NEURAL_BENCHMARK_JSON=' + json.dumps({'model': kind, 'device': device, 'baseline': revision,
              'comparisons': 24, 'timings': summary}), flush=True)
