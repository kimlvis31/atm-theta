"""Bounded parameter search with FP64 management and explicit GPU precision."""
from types import SimpleNamespace
import unittest
import threading
from unittest import mock

import torch

from research.core.optimization.parameter_optimizer import (
    NoValidCandidates, OptimizationCancelled, OptimizerConfig, ParameterOptimizer, ParameterSpace,
    ParameterSpec, ScoreConfig, SimulationObjective, score_results)
from research.core.simulation.gpu import precision


def measureMarketSearch(test, project, ipc):
    """Opt-in FP32 joint benchmark, driven by test_research_launch's read-only IPC."""
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from statistics import median
    from tempfile import TemporaryDirectory
    from research.core.cli import gpu_jobs
    from research.core.cli.gpu_market import validate_market
    from research.core.simulation.gpu.strategy_registry import load_registry

    days = int(os.environ.get('ATM_RESEARCH_DAYS', '7'))
    test.assertIn(days, (7, 30))
    profile_start = os.environ.get('ATM_RESEARCH_SEEK_PROFILE') == 'confirm'
    def prepare():
        job = gpu_jobs.prepare(project, 'example_pathfinder_market.json', 'optimization')
        job['ipcA'] = ipc
        data = job['input']
        data['data']['market']['simulationRange'][1] = f'2024-07-{days+1:02d}T00:00:00Z'
        job['paths']['market'] = validate_market(data)
        data['optimizer'].update(seeker_points = 6500, batch_size = 52000, repetitions = 2,
                                 max_steps = 10, repopulation_interval = 3, seed = 1729)
        test.assertEqual(gpu_jobs._require_job_precision(job, 'optimization'), 32)
        return job

    def wait(done):
        deadline = time.monotonic() + 600
        while not done():
            ipc.processFARRs()
            test.assertLess(time.monotonic(), deadline)
            time.sleep(.001)

    job = prepare()
    data = job['input']
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers = 1) as worker:
        future = worker.submit(gpu_jobs._load_arrays, job)
        wait(future.done)
        prices, analysis, builder, strategy = future.result()
    torch.cuda.synchronize()
    bars = len(job['_timestamps'])
    test.assertEqual(bars, days * 1440)
    test.assertIsNone(analysis)
    print('SEARCH_INPUT', torch.cuda.get_device_name(), bars, 'bars', round(time.perf_counter() - begin, 4),
          's', torch.cuda.max_memory_allocated() - base, 'peak bytes', flush = True)
    specs = [ParameterSpec(**entry) for entry in data['parameterSpecs']]
    names = load_registry(project).resolve(data['strategy']).parameter_names
    scoring = ScoreConfig(**data['scoring'])
    limit = gpu_jobs._available_gpu_bytes(job,'evaluation')
    symbol, = data['symbols']
    def objective(space):
        return SimulationObjective(space, prices, job['configs'], strategy_parameters = names,
            analysis_builder = builder, strategy = strategy, scoring = scoring, initial_balance = data['initialBalance'],
            memory_limit_bytes = limit, record_metrics = True, timestamps = job['_timestamps'], precision = 32)

    def report(label, begin, count):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        peak = torch.cuda.max_memory_allocated() - base
        print(label, count, 'evaluations', round(elapsed, 4), 's', round(count * (bars - 1) / elapsed / 1000, 2),
              'KIPS', peak, 'peak bytes', torch.cuda.max_memory_reserved(), 'reserved bytes', flush = True)
        test.assertLessEqual(peak, limit)
        return elapsed

    def bulk():
        # The example's 4 decimal grid has only 1501 * 18 distinct points.
        from dataclasses import replace
        space = ParameterSpace([replace(spec, decimals = 5) if spec.name == 'MST_Deadzone' else spec
                                for spec in specs], [symbol])
        count = 52000
        index = torch.arange(count, device = prices.device)
        rows = torch.tensor(space.minimum, device = prices.device, dtype = torch.float64).repeat(count, 1)
        rows[:, space.indices['analysis', '5.MST_0.nSamples', 'shared']] = 3 + index % 6
        rows[:, space.indices['analysis', '0.STS.MMACDFast', 'shared']] = 3 + (index // 6) % 3
        rows[:, space.indices['strategy', 'MST_Deadzone', 'shared']] = (5000 + (index // 18) * 5).double() / 100000
        call = objective(space)
        times = []
        for repeat in range(2 if profile_start else 4):
            if profile_start:
                import sys
                from research.core.simulation.gpu import runtime
                durations, loaded = [], []
                compile_code = runtime._Runtime.compile.__code__
                def trace_kernel(frame, event, result):
                    if frame.f_code is compile_code:
                        if event == 'call':
                            durations.append(time.perf_counter())
                        elif event == 'return':
                            elapsed = time.perf_counter() - durations.pop()
                            loaded.append((frame.f_locals['name'], elapsed))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            if profile_start:
                previous = sys.getprofile()
                try:
                    sys.setprofile(trace_kernel)
                    scores = call(rows)
                finally:
                    sys.setprofile(previous)
            else:
                scores = call(rows)
            elapsed = report('SEARCH_BULK_' + str(repeat), begin, count)
            if profile_start:
                compile_time = sum(duration for _, duration in loaded)
                print('SEARCH_KERNELS', repeat, 'compile_and_load_s', round(compile_time, 5),
                      'cached', len(runtime._runtime.kernels), flush=True)
                if not repeat:
                    for name, duration in loaded:
                        if duration > .01:
                            print('SEARCH_HOT', name, round(duration, 5), flush=True)
            test.assertEqual(call.last_plan.analysis_groups, 18)
            test.assertTrue(torch.isfinite(scores).any().item())
            if repeat:
                test.assertTrue(torch.equal(scores, reference))
                times.append(elapsed)
            else:
                reference = scores.clone()
        print('SEARCH_MEDIAN', median(times), 's', 'best', float(reference.max()), flush = True)

    def repeatSearch():
        space = ParameterSpace(specs, [symbol])
        call = objective(space)
        optimizer = ParameterOptimizer(space, call, OptimizerConfig(**data['optimizer']),
                                       device = prices.device, precision = 32)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        result = optimizer.run()
        report('SEARCH_LOOP', begin, result.evaluations)
        test.assertEqual(len(result.steps), 20)
        test.assertEqual(sum(step.evaluations for step in result.steps), result.evaluations)
        test.assertEqual(sum(step.repopulated > 0 for step in result.steps), 6)
        test.assertEqual(result.best_score, result.records[-1]['score'])
        test.assertEqual(result.best_parameters, dict(strategy = result.records[-1]['tradeParams'],
                                                       analysis = result.records[-1]['modelParams']))
        expected = []
        for record in result.records:
            if expected:
                test.assertGreater(record['score'], expected[-1]['score'])
            params = {symbol: record['modelParams']['shared']}
            values = [record['tradeParams']['shared'][name] for name in names]
            single = call.simulator.evaluate(prices, builder(params), [values], job['configs'],
                initial_balance = data['initialBalance'], strategy = strategy, precision = 32,
                operation = 'optimization', timestamps = job['_timestamps'])
            metrics = {key: float(single.field(field)[0]) for key, field in
                       (('nTrades', 'trade_count'), ('finalBalance', 'wallet_balance'), ('growthRate', 'log_growth'),
                        ('volatility', 'log_volatility'), ('tradeVolume', 'trade_volume'))}
            metrics['score'] = float(score_results(single, data['initialBalance'], scoring)[0])
            for key, value in metrics.items():
                test.assertEqual(record[key], value, key)
            # Timeframe keys in persisted JSON objects are strings.
            settings = {str(period): fields for period, fields in builder.resolve_settings(params)[symbol].items()}
            expected.append(dict(metrics, modelParams = dict(strategy = values, analysis = settings),
                                 repetitionIndex = record['repetitionIndex']))
        print('SEARCH_VERIFIED', len(expected), 'records', result.best_metrics, result.best_parameters['analysis'],
              'deadzone', result.best_parameters['strategy']['shared']['MST_Deadzone'], flush = True)
        return expected, result.evaluations

    try:
        bulk()
        if profile_start:
            return
        expected, count = repeatSearch()
    finally:
        builder.close()
    del prices, builder, strategy, job
    with TemporaryDirectory(dir = Path(__file__).parent, prefix = 'result_benchmark_') as root:
        jobs = gpu_jobs.OptimizationJobs(root)
        try:
            job = prepare()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            code = jobs.start(job)
            wait(lambda: jobs.status(code)['state'] in ('completed', 'failed', 'cancelled'))
            test.assertEqual(jobs.status(code)['state'], 'completed', jobs.status(code))
            report('SEARCH_IPC_SAVE', begin, count)
            target = jobs.store.read(code)['results']['0']
            tc = jobs.store.read_trade_config(code, 0)
            test.assertEqual(len(target['records']), len(expected))
            for actual, wanted in zip(target['records'], expected):
                for key, value in wanted.items():
                    test.assertEqual(actual[key], value, key)
            test.assertEqual(target['bestResult'], target['records'][-1])
            test.assertEqual(tc['teff_functionParams'], expected[-1]['modelParams']['strategy'])
            test.assertEqual(target['config']['analysisParameters'], expected[-1]['modelParams']['analysis'])
            print('SEARCH_SAVED_MATCH', len(expected), 'records', flush = True)
        finally:
            jobs.close()


class OptimizationQueueTests(unittest.TestCase):
    def testPausedWorkerShutdownAndQueuedCancellationReleaseRunners(self):
        from research.core.optimization.jobs import OptimizationJobManager
        manager = OptimizationJobManager()
        self.addCleanup(manager.shutdown)
        entered, proceed = threading.Event(), threading.Event()
        def runner(*, should_stop, progress):
            entered.set()
            proceed.wait(2)
            if should_stop():
                raise OptimizationCancelled()
            return 'done'
        manager.submit('first', runner)
        self.assertTrue(entered.wait(1))
        manager.pause('first')
        manager.submit('second', runner)
        manager.cancel('second')
        self.assertEqual(manager.status('second')['state'], 'cancelled')
        self.assertNotIn('runner', manager._jobs['second'])
        proceed.set()
        manager.shutdown()
        self.assertEqual(manager.status('first')['state'], 'cancelled')
        self.assertFalse(manager._thread.is_alive())
        self.assertNotIn('runner', manager._jobs['first'])

    def testQueueCodesAndFailureAreIndependent(self):
        from research.core.optimization.jobs import OptimizationJobManager
        manager = OptimizationJobManager()
        self.addCleanup(manager.shutdown)
        done = threading.Event()
        def fail(**callbacks):
            raise ValueError('expected failure')
        def success(**callbacks):
            done.set()
            return 42
        manager.submit('failure', fail)
        with self.assertRaises(ValueError):
            manager.submit('failure', success)
        manager.submit('success', success)
        self.assertTrue(done.wait(1))
        # Wait for the second runner to publish its return value under the lock.
        with manager._condition:
            manager._condition.wait_for(lambda: manager.status('success')['state'] == 'completed', timeout = 1)
        self.assertEqual(manager.status('failure')['state'], 'failed')
        self.assertEqual(manager.result('success'), 42)
        with self.assertRaises(ValueError):
            manager.submit('../escape', success)


class ParameterOptimizerTests(unittest.TestCase):
    def test_execution_scope_reuses_only_idle_roles_in_the_bound_context(self):
        from research.core.optimization.execution_scope import ExecutionScope
        import research.core.optimization.execution_scope as execution
        scope = ExecutionScope()
        first,second = object(),object()
        caller,event = mock.Mock(),mock.Mock()
        workers = [mock.Mock() for _ in range(4)]
        with mock.patch.object(execution,'context_identity',return_value=(0,123)), \
             mock.patch('torch.cuda.current_stream',return_value=caller), \
             mock.patch('torch.cuda.Stream',side_effect=workers) as create, \
             mock.patch('torch.cuda.Event',return_value=event):
            with scope.use('evaluation',first,'cuda:0'):
                pool = scope.streams('evaluation',first,'cuda:0')
                with self.assertRaisesRegex(RuntimeError,'already active'):
                    with scope.use('evaluation',second,'cuda:0'):
                        self.fail('Concurrent scope role was accepted')
            with scope.use('evaluation',second,'cuda:0'):
                self.assertIs(scope.streams('evaluation',second,'cuda:0'),pool)
            self.assertEqual(create.call_count,2)
            caller.wait_event.assert_called_with(event)
            with scope.use('preparation',first,'cuda:0'):
                self.assertIsNot(scope.streams('preparation',first,'cuda:0'),pool)
            self.assertEqual(create.call_count,4)
            with self.assertRaises(OptimizationCancelled):
                with scope.use('evaluation',first,'cuda:0'):
                    raise OptimizationCancelled()
            caller.synchronize.assert_called_once()
            self.assertEqual(scope._active,{})
            with mock.patch.object(execution,'context_identity',return_value=(0,456)):
                with self.assertRaisesRegex(RuntimeError,'context'):
                    with scope.use('evaluation',first,'cuda:0'):
                        self.fail('Changed context was accepted')
            with mock.patch.object(execution.threading,'current_thread',return_value=object()):
                with self.assertRaisesRegex(RuntimeError,'thread'):
                    with scope.use('evaluation',first,'cuda:0'):
                        self.fail('Changed thread was accepted')

    def setUp(self):
        patch = mock.patch.object(precision, 'DATATYPE_PRECISION', 32)
        patch.start()
        self.addCleanup(patch.stop)

    def testCpuQuadraticConvergesWithRoundedAndFixedParametersInBoundedBatches(self):
        space = ParameterSpace((ParameterSpec('x', -2, 2, decimals = 2),
                                ParameterSpec('fixed', 1, 3, decimals = 1, fixed = 2.04)), ('BTCUSDT',))
        batches = []

        def objective(values):
            self.assertEqual(values.device.type, 'cpu')
            self.assertEqual(values.dtype, torch.float64)
            self.assertLessEqual(len(values), 3)
            self.assertTrue(bool(((values[:, 0] >= -2) & (values[:, 0] <= 2)).all()))
            torch.testing.assert_close(values * 100, (values * 100).round(), rtol = 0, atol = 2e-5)
            self.assertTrue(bool((values[:, 1] == 2).all()))
            batches.append(len(values))
            return -(values[:, 0] - 0.75).square()

        config = OptimizerConfig(seeker_points = 8, batch_size = 3, max_steps = 45,
                                  learning_rate = 0.15, scoring_samples = 100,
                                  repopulation_interval = 5, repopulation_ratio = 0.25)
        summaries = []
        result = ParameterOptimizer(space, objective, config, device = 'cpu').run(progress = summaries.append)
        self.assertGreater(result.best_score, -0.01)
        self.assertLessEqual(abs(result.best_parameters['strategy']['shared']['x'] - 0.75), 0.1)
        self.assertEqual(result.best_parameters['strategy']['shared']['fixed'], 2.0)
        self.assertEqual(result.evaluations, sum(batches))
        self.assertEqual(result.evaluations, sum(step.evaluations for step in result.steps))
        self.assertEqual(tuple(summaries), result.steps)
        self.assertTrue(any(step.repopulated for step in result.steps))
        self.assertEqual([s.best_score for s in result.steps], sorted(s.best_score for s in result.steps))

    def testPerSymbolMappingSharedAnalysisAndFixedOnlySearch(self):
        space = ParameterSpace((ParameterSpec('scale', 0, 2, fixed = 0.5, scope = 'BTCUSDT'),
                                ParameterSpec('scale', 0, 2, fixed = 1.5, scope = 'ETHUSDT'),
                                ParameterSpec('window', 1, 20, decimals = 0, fixed = 5, kind = 'analysis')),
                               ('BTCUSDT', 'ETHUSDT'))
        values = torch.tensor([[0.5, 1.5, 5]])
        self.assertEqual(space.strategy_tensor(values, ['scale']).shape, (1, 2, 1))
        torch.testing.assert_close(space.strategy_tensor(values, ['scale']), torch.tensor([[[0.5], [1.5]]]))
        self.assertEqual(space.for_symbols(values[0], 'analysis'),
                         {'BTCUSDT': {'window': 5}, 'ETHUSDT': {'window': 5}})
        result = ParameterOptimizer(space, lambda v: v.sum(dim = 1), device = 'cpu').run()
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.best_score, 7)
        self.assertEqual(len(result.steps), 1)
        self.assertTrue(result.steps[0].stopped)

    def testSeedRepetitionsAndEmaStoppingAreDeterministic(self):
        space = ParameterSpace((ParameterSpec('x', -1, 1, decimals = 2),), ('BTCUSDT',))
        config = OptimizerConfig(seeker_points = 3, batch_size = 2, max_steps = 20,
                                  repetitions = 2, scoring_samples = 2,
                                  repopulation_interval = 1, repopulation_ratio = 0.5)
        objective = lambda values: torch.ones(len(values), dtype = values.dtype, device = values.device)
        first = ParameterOptimizer(space, objective, config, device = 'cpu').run()
        second = ParameterOptimizer(space, objective, config, device = 'cpu').run()
        self.assertEqual(first, second)
        self.assertEqual(len(first.steps), 6)
        self.assertEqual([s.repetition for s in first.steps], [1, 1, 1, 2, 2, 2])
        self.assertTrue(first.steps[2].stopped)
        self.assertTrue(first.steps[5].stopped)

    def testCancellationPreventsTheNextObjectiveBatch(self):
        space = ParameterSpace((ParameterSpec('x', 0, 1),), ('BTCUSDT',))
        batches = []

        def objective(values):
            batches.append(len(values))
            return values[:, 0]

        optimizer = ParameterOptimizer(space, objective, OptimizerConfig(seeker_points = 4, batch_size = 2),
                                       device = 'cpu')
        with self.assertRaises(OptimizationCancelled):
            optimizer.run(should_stop = lambda: bool(batches))
        self.assertEqual(batches, [2])
        with self.assertRaises(TypeError):
            optimizer.run(progress = True)

    def testAllActiveCoordinateFamiliesShareOneLargeBatchAndFixedColumnIsPreserved(self):
        specs = [ParameterSpec(f'p{index}', 0, 1, decimals = 3,
                               fixed = 0.25 if index == 25 else None) for index in range(26)]
        space = ParameterSpace(specs, ('BTCUSDT',))
        batches = []

        def objective(values):
            batches.append(len(values))
            self.assertEqual(values.shape[1], 26)
            self.assertTrue(bool((values[:, 25] == 0.25).all()))
            if len(values) == 51000:
                # First 1,000 are bases, followed by 25 pairs of 1,000 probes.
                original = values[:1000].repeat(50, 1)
                changed = (values[1000:] != original).sum(dim = 1)
                self.assertTrue(bool((changed <= 1).all()))
            return -(values - 0.5).square().sum(dim = 1)

        result = ParameterOptimizer(space, objective, OptimizerConfig(seeker_points = 1000,
            batch_size = 52000, max_steps = 1), device = 'cpu').run()
        self.assertEqual(batches, [51000, 1000])
        self.assertEqual(result.evaluations, 52000)
        self.assertEqual(result.best_parameters['strategy']['shared']['p25'], 0.25)

    def testInvalidCandidatesNeverBecomeBestAndAllFixedInvalidFailsOnce(self):
        fixed = ParameterSpace((ParameterSpec('x', 0, 1, fixed = 0.5),), ('BTCUSDT',))
        objective = mock.Mock(side_effect = lambda values: torch.full((len(values),), -float('inf')))
        with self.assertRaisesRegex(NoValidCandidates, 'No valid candidate among 1 evaluations'):
            ParameterOptimizer(fixed, objective, device = 'cpu').run()
        self.assertEqual(objective.call_count, 1)
        # Zero is a legitimate optimum for an unrelated custom objective.
        zero = ParameterOptimizer(fixed, lambda values: torch.zeros(len(values)), device = 'cpu').run()
        self.assertEqual(zero.best_score, 0)
        space = ParameterSpace((ParameterSpec('x', -1, 1),), ('BTCUSDT',))

        def partial(values):
            self.assertTrue(bool(torch.isfinite(values).all()))
            scores = torch.full((len(values),), -float('inf'))
            scores[0] = -values[0, 0].square()
            return scores

        result = ParameterOptimizer(space, partial, OptimizerConfig(seeker_points = 3, max_steps = 2),
                                     device = 'cpu').run()
        self.assertTrue(torch.isfinite(torch.tensor(result.best_score)))

    def testMalformedObjectiveAndInvalidSpecificationsAreExplicitErrors(self):
        valid = ParameterSpace((ParameterSpec('x', 0, 1),), ('BTCUSDT',))
        for objective in (lambda v: [1] * len(v), lambda v: torch.zeros((len(v), 1)),
                           lambda v: torch.zeros(len(v), dtype = torch.int64),
                           lambda v: torch.full((len(v),), float('nan'))):
            with self.assertRaises(ValueError):
                ParameterOptimizer(valid, objective, device = 'cpu').run()
        invalid = ((ParameterSpec('x', 2, 1),), (ParameterSpec('x', 0, 1, fixed = 2),),
                    (ParameterSpec('x', 0, 1, decimals = -1),),
                    (ParameterSpec('x', 0, 1, scope = 'BTCUSDT'),),
                    (ParameterSpec('x', 0, 1), ParameterSpec('x', 0, 1)))
        for specs in invalid:
            with self.subTest(specs = specs):
                with self.assertRaises(ValueError):
                    ParameterSpace(specs, ('BTCUSDT', 'ETHUSDT'))
        for settings in ({'batch_size': 0}, {'max_steps': 0}, {'beta_velocity': 1},
                          {'learning_rate': float('nan')}, {'seed': True}):
            with self.assertRaises(ValueError):
                OptimizerConfig(**settings)
        for bits in (4, 8, 64, 'FP4', 'FP8', True):
            with self.subTest(precision=bits), self.assertRaises(ValueError):
                ParameterOptimizer(valid, lambda v: v[:, 0], device = 'cpu', precision=bits)

    def testQuantizedBoundsNeverEscapeOriginalRange(self):
        space = ParameterSpace((ParameterSpec('x', 0.014, 0.026, decimals = 2),), ('BTCUSDT',))
        result = ParameterOptimizer(space, lambda v: v[:, 0], device = 'cpu').run()
        self.assertEqual(result.best_parameters['strategy']['shared']['x'], 0.02)
        self.assertEqual(result.evaluations, 1)

    def testFp64ManagementPreservesBoundsCandidatesScoresAndBestValuesBelowFp32Resolution(self):
        lower, upper = 1.000000001, 1.000000009
        space = ParameterSpace((ParameterSpec('x', lower, upper, decimals = 9),), ('BTCUSDT',))
        roundedUpper = space.maximum[0]
        observed = []
        def objective(values):
            self.assertEqual(values.dtype, torch.float64)
            self.assertTrue(bool(((values[:, 0] >= lower) & (values[:, 0] <= upper)).all()))
            observed.extend(values[:, 0].tolist())
            return values[:, 0]
        result = ParameterOptimizer(space, objective,
            OptimizerConfig(seeker_points = 2, batch_size = 4, max_steps = 1), device = 'cpu').run()
        self.assertGreater(len(set(observed)), 1)
        self.assertEqual(result.best_score, roundedUpper)
        self.assertEqual(result.best_parameters['strategy']['shared']['x'], roundedUpper)
        self.assertGreater(result.best_score, float(torch.tensor(roundedUpper, dtype = torch.float32)))

    def testPublicOptimizerRejectsFp64ComputationBeforeCallingObjective(self):
        space = ParameterSpace((ParameterSpec('x', 0, 1),), ('BTCUSDT',))
        objective = mock.Mock()
        with self.assertRaises(ValueError):
            ParameterOptimizer(space, objective, device = 'cpu', precision=64)
        objective.assert_not_called()

    def testDefaultPrecisionIsFp32AndGpuUnsupportedModeStopsBeforeSearch(self):
        space = ParameterSpace((ParameterSpec('x',0,1),),('BTCUSDT',))
        objective = mock.Mock()
        with mock.patch.object(precision,'DATATYPE_PRECISION',64):
            self.assertEqual(ParameterOptimizer(space,objective,device='cpu').precision,32)
        optimizer = ParameterOptimizer(space,objective,device='cuda',precision='FP16')
        with mock.patch('research.core.optimization.parameter_optimizer.require_precision',side_effect=RuntimeError('unsupported GPU')) as required:
            with self.assertRaisesRegex(RuntimeError,'unsupported GPU'):
                optimizer.run()
        required.assert_called_once_with('optimization',16,device=torch.device('cuda'))
        objective.assert_not_called()

    def testReferenceScoreModesAndActualDrawdownFilter(self):
        fields = {'wallet_balance': torch.tensor([1000.0, 2000.0]),
                  'log_growth': torch.tensor([0.00001, -0.00001]),
                  'log_volatility': torch.tensor([0.1, 0.2]),
                  'trade_volume': torch.tensor([1.0, 2.0]),
                  'maximum_drawdown': torch.tensor([0.1, 0.9])}
        result = SimpleNamespace(field = fields.__getitem__)
        torch.testing.assert_close(score_results(result), -torch.expm1(-fields['wallet_balance'].double() / 1000))
        torch.testing.assert_close(score_results(result, config = ScoreConfig(mode = 'GROWTHRATE')),
                                   torch.tensor([2.0, 0.5], dtype = torch.float64))
        volatility = torch.exp(-fields['log_volatility'].double() * 0.1)
        volume = -torch.expm1(-fields['trade_volume'].double())
        torch.testing.assert_close(score_results(result, config = ScoreConfig(mode = 'VOLATILITY')),
                                   volatility * volume)
        torch.testing.assert_close(score_results(result, config = ScoreConfig(mode = 'SHARPERATIO')),
                                   torch.tensor([2.0, 0.5], dtype = torch.float64) * volatility * volume)
        filtered = score_results(result, config = ScoreConfig(max_drawdown = 0.5))
        self.assertGreater(float(filtered[0]), 0)
        self.assertTrue(bool(torch.isneginf(filtered[1])))
        invalid = SimpleNamespace(field = lambda name: torch.tensor([0.9]) if name == 'maximum_drawdown'
                                   else fields[name][:1])
        fixed = ParameterSpace((ParameterSpec('x', 0, 1, fixed = 0.5),), ('BTCUSDT',))
        with self.assertRaises(NoValidCandidates):
            ParameterOptimizer(fixed, lambda values: score_results(invalid, config = ScoreConfig(max_drawdown = 0.5)),
                                 device = 'cpu').run()


class CudaParameterOptimizerTests(unittest.TestCase):
    def testParameter16SelectionKeepsManagedQuantityBeforeEngineConversion(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        quantity=.1234567891
        levels=(100.1234567891,101.1234567891,101.1234567891,101.1234567891,101.1234567891)
        prices=torch.tensor([[[value,value+1,value-1,value] for value in levels]],device='cuda',dtype=torch.float64)
        analysis=torch.arange(5,device='cuda',dtype=torch.float32).reshape(1,5,1)*60
        config=SymbolConfig(symbol='BTCUSDT',price_precision=10,quantity_precision=10,quote_precision=10)
        for fixed in (False,True):
            with self.subTest(fixed_quantity=fixed):
                other=quantity if fixed else .1234567892
                candidates=torch.tensor([[.001,quantity],[.002,other]],device='cuda',dtype=torch.float64)
                original=candidates.clone()
                space=ParameterSpace((ParameterSpec('threshold',.001,.002,decimals=3),
                    ParameterSpec('quantity',quantity,other,decimals=10,fixed=quantity if fixed else None)),('BTCUSDT',))
                simulator=GPUSimulator()
                objective=SimulationObjective(space,prices,[config],strategy_parameters=('threshold','quantity'),
                    strategy=momentum_strategy(),analysis=analysis,simulator=simulator,initial_balance=1000.1234567891,
                    engine_precision=32,analysis_precision=16,strategy_parameter_precision=16,inference_precision=16,record_metrics=True)
                with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as calls:scores=objective(candidates)
                self.assertTrue(torch.equal(candidates,original))
                evaluated=calls.call_args.args[2]
                self.assertEqual(evaluated.dtype,torch.float64)
                self.assertTrue(torch.equal(evaluated[:,1],original[:,1]))
                self.assertFalse(torch.equal(original[:,1],original[:,1].half().double()))
                reference=simulator.evaluate(prices,analysis,original,[config],strategy=momentum_strategy(),
                    initial_balance=1000.1234567891,engine_precision=32,analysis_precision=16,strategy_parameter_precision=16,inference_precision=16)
                torch.testing.assert_close(scores,score_results(reference,1000.1234567891),rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(reference.positions[:,0,0],original[:,1].float(),rtol=0,atol=0)
                self.assertIn(objective.best_evaluated_parameters['strategy']['shared']['quantity'],(quantity,other))

    def testEngine32ObjectiveUsesFP32MomentumQuantityAndExternalOrders(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategies import order_batch_strategy
        quantity,limit=.1234567891,100.1234567891
        levels=(100.1234567891,101.1234567891,101.1234567891,101.1234567891,101.1234567891)
        prices=torch.tensor([[[value,value+2,value-2,value] for value in levels]],device='cuda',dtype=torch.float64)
        clock=torch.arange(5,device='cuda',dtype=torch.float32).reshape(1,5,1)*60
        timestamps=torch.arange(5,device='cuda',dtype=torch.int64)*60+1767225600
        orders=torch.zeros((1,5,8),device='cuda',dtype=torch.float64)
        orders[0,0]=torch.tensor([1,1,quantity,1,limit,0,180,0],device='cuda',dtype=torch.float64)
        orders[0,2]=torch.tensor([2,-1,0,0,0,0,0,1],device='cuda',dtype=torch.float64)
        config=SymbolConfig(symbol='BTCUSDT',price_precision=10,quantity_precision=10,quote_precision=10)
        cases=((momentum_strategy(),clock,('threshold','quantity'),
            [ParameterSpec('threshold',.001,.002,decimals=3),
             ParameterSpec('quantity',quantity,quantity,decimals=10,fixed=quantity)],[[.001,quantity],[.002,quantity]]),
            (order_batch_strategy(1),orders,('reserved',),[ParameterSpec('reserved',1,2,decimals=0)],[[1.],[2.]]))
        for strategy,analysis,names,specs,values in cases:
            with self.subTest(strategy=strategy.name):
                candidates=torch.tensor(values,device='cuda',dtype=torch.float64)
                original=candidates.clone()
                space=ParameterSpace(specs,('BTCUSDT',))
                simulator=GPUSimulator()
                objective=SimulationObjective(space,prices,[config],strategy_parameters=names,analysis=analysis,
                    timestamps=timestamps,strategy=strategy,simulator=simulator,initial_balance=1000.1234567891,
                    engine_precision=32,analysis_precision=32,inference_precision=32,record_metrics=True)
                observed=[]
                evaluate=simulator.evaluate
                def capture(*args,**kwargs):
                    result=evaluate(*args,**kwargs)
                    observed.append(result)
                    return result
                with mock.patch.object(simulator,'evaluate',side_effect=capture):scores=objective(candidates)
                self.assertTrue(torch.equal(candidates,original))
                self.assertEqual(len(observed),1)
                reference=evaluate(prices,analysis,candidates,[config],strategy=strategy,timestamps=timestamps,
                    initial_balance=1000.1234567891,engine_precision=32,analysis_precision=32,inference_precision=32)
                for name in ('stats','positions'):
                    torch.testing.assert_close(getattr(observed[0],name),getattr(reference,name),rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(scores,score_results(reference,1000.1234567891),rtol=0,atol=0,equal_nan=True)
                single=evaluate(prices,analysis,candidates[:1],[config],strategy=strategy,timestamps=timestamps,
                    initial_balance=1000.1234567891,engine_precision=32,analysis_precision=32,inference_precision=32,
                    record_events=True)
                fills=single.fill_events()
                self.assertGreater(len(fills),0)
                self.assertEqual(fills[0]['quantity'],float(torch.tensor(quantity,dtype=torch.float32)))
                if strategy.contract=='orders':self.assertEqual(fills[0]['price'],float(torch.tensor(limit,dtype=torch.float32)))
                else:self.assertEqual(observed[0].positions[0,0,0].item(),float(torch.tensor(quantity,dtype=torch.float32)))

    def testEngine32ObjectivePreservesManagedInputsAndUsesFP32Accounts(self):
        """Managed inputs are retained and the engine selects FP32 financial arithmetic."""
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from research.core.simulation.gpu.strategies import target_strategy
        levels=(100000000.13,100000000.37,100000000.19,100000000.61,
                100000000.43,100000000.29,100000000.71,100000000.53)
        prices=torch.tensor([[[value,value+1,value-1,value] for value in levels]],device='cuda',dtype=torch.float64)
        analysis=torch.tensor([[[1.,.375],[1.,.625],[1.,.25],[-1.,.5],[-1.,.375],
            [1.,.625],[1.,.25],[1.,.5]]],device='cuda',dtype=torch.float32)
        initial=1000000000.1234567
        configs=[SymbolConfig(symbol='BTCUSDT',leverage=3,allocation_ratio=.75,
            max_allocation=123456789.12345678,price_precision=8,quantity_precision=8,quote_precision=8,
            market_fee=.000500000013,limit_fee=.000200000007)]
        candidates=torch.tensor([[.5],[.625]],device='cuda',dtype=torch.float64)
        original=candidates.clone()
        space=ParameterSpace((ParameterSpec('scale',.5,.625,decimals=4),),('BTCUSDT',))
        simulator=GPUSimulator()
        objective=SimulationObjective(space,prices,configs,strategy_parameters=('scale',),analysis=analysis,
            simulator=simulator,strategy=target_strategy(),initial_balance=initial,record_metrics=True,
            engine_precision=32,analysis_precision=32,inference_precision=32)
        observed=[]
        evaluate=simulator.evaluate
        def capture(*args,**kwargs):
            result=evaluate(*args,**kwargs)
            observed.append(result)
            return result
        with mock.patch.object(simulator,'evaluate',side_effect=capture) as calls:
            scores=objective(candidates)
        self.assertTrue(torch.equal(candidates,original))
        self.assertEqual(objective.prices.dtype,torch.float64)
        self.assertTrue(torch.equal(objective.prices,prices))
        self.assertFalse(torch.equal(prices,prices.float().double()))
        self.assertEqual(len(observed),1)
        call=calls.call_args
        self.assertEqual(call.kwargs['operation'],'optimization')
        self.assertEqual(call.kwargs['engine_precision'],32)
        self.assertEqual(call.kwargs['analysis_precision'],32)
        self.assertEqual(call.args[0].dtype,torch.float64)
        self.assertTrue(torch.equal(call.args[0],prices))
        self.assertEqual(call.args[1].dtype,torch.float32)
        self.assertEqual(call.args[2].dtype,torch.float64)
        reference=evaluate(prices,analysis,candidates.float(),configs,initial_balance=initial,
            strategy=target_strategy(),engine_precision=32,analysis_precision=32,inference_precision=32,
            record_events=False)
        for name in ('stats','positions'):
            self.assertEqual(getattr(observed[0],name).dtype,torch.float64 if name=='stats' else torch.float32)
            torch.testing.assert_close(getattr(observed[0],name),getattr(reference,name),rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(scores,score_results(reference,initial),rtol=0,atol=0,equal_nan=True)
        self.assertGreater(reference.field('trade_count').sum().item(),0)
        self.assertEqual(reference.positions.dtype,torch.float32)
        best=int(scores.argmax())
        self.assertEqual(objective.best_metrics['finalBalance'],reference.field('wallet_balance')[best].item())
        self.assertEqual(objective.best_metrics['nTrades'],int(reference.field('trade_count')[best]))

    def test_parameter16_preserves_managed_candidates_and_replays_saved_winner(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        prices=torch.full((1,4,4),100.,device='cuda',dtype=torch.float32)
        analysis=torch.tensor([[[1.,.5]]*4],device='cuda')
        space=ParameterSpace((ParameterSpec('scale',.3,.3001,decimals=4),),('BTC',))
        candidates=torch.tensor([[.3],[.3001]],device='cuda',dtype=torch.float64)
        original=candidates.clone()
        config=SymbolConfig(quantity_precision=6)
        objective=SimulationObjective(space,prices,[config],strategy_parameters=('scale',),analysis=analysis,
            engine_precision=32,analysis_precision=32,strategy_parameter_precision=16,record_metrics=True)
        scores=objective(candidates)
        self.assertTrue(torch.equal(candidates,original))
        selected=objective.best_evaluated_parameters['strategy']['shared']['scale']
        self.assertIn(selected,(.3,.3001))
        rerun=GPUSimulator().evaluate(prices,analysis,[[selected]],[config],
            engine_precision=32,analysis_precision=32,strategy_parameter_precision=16,operation='optimization')
        self.assertEqual(rerun.positions.dtype,torch.float32)
        self.assertEqual(float(score_results(rerun)[0]),float(scores.max()))
        result=ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=1,batch_size=8,max_steps=1),
            device='cuda',precision=32).run()
        self.assertEqual(result.best_parameters,result.best_evaluated_parameters)
        self.assertEqual(result.records[-1]['tradeParams']['shared']['scale'],
            result.best_parameters['strategy']['shared']['scale'])

    def test_thirty_day_plus_one_objective_executes_final_bridge_once(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        bars=30*1440+1
        prices=torch.full((2,bars,4),100.,device='cuda')
        analysis=torch.zeros((2,bars,2),device='cuda');analysis[:,:,0]=1
        analysis[:,-4:,1]=torch.tensor((.3,.6,.2,.5),device='cuda')
        configs=[SymbolConfig(leverage=2,allocation_ratio=.5) for _ in range(2)]
        space=ParameterSpace((ParameterSpec('scale',.1,1.),),('BTC','ETH'))
        candidates=torch.tensor([[.3],[.6],[1.]],device='cuda',dtype=torch.float64)
        parameters=space.strategy_tensor(candidates,('scale',)).float()
        full=GPUSimulator().evaluate(prices,analysis,parameters,configs,precision=32,
            operation='optimization',_allow_pipeline=False)
        objective=SimulationObjective(space,prices,configs,strategy_parameters=('scale',),
            analysis=analysis,record_metrics=True)
        expected=score_results(full)
        self.assertGreater(full.field('trade_count').sum().item(),0)
        self.assertTrue(torch.equal(objective(candidates),expected))
        self.assertEqual(objective.last_plan.window_count,2)
        best=int(expected.argmax())
        self.assertEqual(objective.best_metrics['nTrades'],int(full.field('trade_count')[best]))
        self.assertEqual(objective.best_metrics['finalBalance'],float(full.field('wallet_balance')[best]))

    def test_unrecorded_candidate_checkpoints_preserve_every_statistic_position_and_rank(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategies import target_strategy,order_batch_strategy
        bars=13
        levels=(100.,100.,101.,104.,98.,100.,103.,2.,100.,101.,98.,102.,100.)
        prices=torch.tensor([[[v,v+2,max(.5,v-2),v] for v in levels]]*2,device='cuda',dtype=torch.float32)
        target=torch.tensor([[[1 if t<9 else -1,(.6,.9,.6,.3,1.,.4,.7)[t%7]] for t in range(bars)]]*2,
            device='cuda',dtype=torch.float32)
        times=torch.arange(bars,device='cuda',dtype=torch.int64)*60+1767225600
        clock=(times-times[0]).to(torch.float32).view(1,bars,1).expand(2,-1,-1).contiguous()
        orders=torch.zeros((2,bars,16),device='cuda')
        for t,handlers in {0:((1,1,8.,1,99.,0,120,0),),
                2:((4,1,0.,0,0.,0,0,0),(1,1,3.,0,0.,0,0,0)),
                4:((3,-1,.5,1,100.,2,0,1),),9:((2,-1,0.,0,0.,0,0,1),)}.items():
            for slot,handler in enumerate(handlers):
                orders[:,t,slot*8:(slot+1)*8]=torch.tensor(handler,device='cuda')
        configs=[SymbolConfig(leverage=10,isolated=False,allocation_ratio=.5,order_type='LIMIT',order_offset=.0005),
            SymbolConfig(leverage=10,allocation_ratio=.5,order_type='ADAPTIVE',order_offset=0,
                fsl_immediate=.03,fsl_close=.02)]
        depth=torch.full((2,bars,13),10000.,device='cuda');depth[:,:,12]=0
        liquidity=torch.tensor([[[10.,5.,0.]]*bars]*2,device='cuda',dtype=torch.float64)
        cases=((target_strategy(),target,[[1.],[.5],[.3]],(16,32)),
            (momentum_strategy(),clock,[[.001,1.],[.015,5.],[.03,10.]],(16,32)),
            (order_batch_strategy(2),orders,[[1.],[2.],[3.]],(32,)))
        for strategy,analysis,candidates,precisions in cases:
            for bits in precisions:
                with self.subTest(strategy=strategy.name,bits=bits):
                    simulator=GPUSimulator()
                    def evaluate(begin,end,continuation=None,nonfinal=False):
                        return simulator.evaluate(prices[:,begin:end],analysis[:,begin:end],candidates,configs,
                            strategy=strategy,engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,operation='optimization',initial_balance=1000.,
                            timestamps=times[begin:end],consider_slippage=True,depth=depth[:,begin:end],
                            partial_limit_fills=True,liquidity=liquidity[:,begin:end],
                            continuation=continuation,return_continuation=nonfinal,_allow_pipeline=False)
                    full=evaluate(0,bars)
                    self.assertTrue(torch.isfinite(full.stats).all().item())
                    self.assertGreater(full.field('trade_count').sum().item(),0)
                    begin=0;continuation=None
                    for end in (4,8,12,bars):
                        result=evaluate(begin,end,continuation,end!=bars)
                        self.assertIsNone(result.events)
                        self.assertIsNone(result.account_history)
                        continuation=result.continuation;begin=end-1
                        if end!=bars:
                            self.assertEqual(tuple(continuation.trade_count.shape),(3,))
                            self.assertEqual(continuation.bar_offset,end-1)
                    torch.testing.assert_close(result.stats,full.stats,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(result.positions,full.positions,rtol=0,atol=0,equal_nan=True)
                    expected,actual=score_results(full),score_results(result)
                    self.assertTrue(torch.equal(actual,expected))
                    self.assertTrue(torch.equal(torch.argsort(actual,descending=True,stable=True),
                        torch.argsort(expected,descending=True,stable=True)))

    def test_streamed_objective_bounds_before_iteration_and_keeps_group_winner_metrics(self):
        from research.core.simulation.gpu.engine import SymbolConfig
        symbols=('BTC','ETH')
        bars=13
        host_prices=torch.tensor([[[100.,102.,98.,100.]]*bars]*2)
        host_analysis=torch.tensor([[[1 if t<8 else -1,(.25,.5,.75)[t%3]] for t in range(bars)]]*2)
        prices,analysis=host_prices.cuda(),host_analysis.cuda()
        space=ParameterSpace((ParameterSpec('scale',.1,1.,decimals=2),
            ParameterSpec('factor',1,2,decimals=0,kind='analysis')),symbols)
        candidates=torch.tensor([[.5,1.],[.8,2.],[.5,1.],[.3,1.]],device='cuda',dtype=torch.float64)
        configs=[SymbolConfig(allocation_ratio=.5),SymbolConfig(allocation_ratio=.5,isolated=False)]
        def build(parameters):
            output=analysis.clone();output[:,:,1]*=parameters[symbols[0]]['factor']
            return output
        class Source:
            shape=tuple(host_prices.shape)
            device=prices.device
            workspace_bytes=0
            calls=closed=yielded=0
            gap=False
            def iter_chunks(self,parameters,*,chunk_bars,should_stop=None):
                self.calls+=1
                try:
                    for start in range(0,bars,chunk_bars):
                        end=min(bars,start+chunk_bars)
                        features=host_analysis[:,start:end].clone()
                        features[:,:,1]*=parameters[symbols[0]]['factor']
                        self.yielded+=1
                        shift=60 if self.gap and start else 0
                        yield SimpleNamespace(symbols=symbols,timestamps=tuple(range(start*60+shift,end*60+shift,60)),
                            prices=host_prices[:,start:end].cuda(),features=features.cuda())
                finally:
                    self.closed+=1
        source=Source();source.symbols=symbols
        full=SimulationObjective(space,prices,configs,strategy_parameters=('scale',),analysis_builder=build,record_metrics=True)
        chunked=SimulationObjective(space,prices,configs,strategy_parameters=('scale',),analysis_builder=build,
            record_metrics=True,chunk_bars=4)
        streamed=SimulationObjective(space,None,configs,strategy_parameters=('scale',),market_stream=source,
            record_metrics=True,chunk_bars=4,buffer_count=1)
        expected=full(candidates)
        for objective in (chunked,streamed):
            torch.testing.assert_close(objective(candidates),expected,rtol=0,atol=0)
            self.assertEqual(objective.best_metrics,full.best_metrics)
            self.assertEqual(objective._best_rank,full._best_rank)
            self.assertEqual(objective.last_plan.window_count,4)
            self.assertGreater(objective.last_plan.checkpoint_bytes,0)
        self.assertEqual(source.calls,source.closed)
        ahead=SimulationObjective(space,None,configs,strategy_parameters=('scale',),market_stream=source,
            record_metrics=True,chunk_bars=4,buffer_count=2)
        torch.testing.assert_close(ahead(candidates),expected,rtol=0,atol=0)
        self.assertEqual(ahead.best_metrics,full.best_metrics)
        self.assertEqual(ahead.last_stream_diagnostics['selected_buffer_count'],2)
        self.assertEqual(ahead.last_stream_diagnostics['prepared_chunks'],8)
        self.assertEqual(ahead.last_stream_diagnostics['consumed_chunks'],8)
        self.assertEqual(ahead.last_stream_diagnostics['prefetched_chunks'],6)
        self.assertEqual(ahead.last_stream_diagnostics['max_pending_chunks'],1)
        self.assertEqual(source.calls,source.closed)
        budget=streamed._plan(4,[3,1],32,8).estimated_gpu_additional_bytes
        ahead.memoryLimit=budget
        calls=source.calls
        with self.assertRaisesRegex(MemoryError,'not reduced automatically'):
            ahead(candidates)
        self.assertEqual(source.calls,calls)
        self.assertEqual(ahead.bufferCount,2)
        self.assertEqual(ahead.last_stream_diagnostics['selected_buffer_count'],2)
        self.assertIsNone(ahead.last_stream_diagnostics['fallback_reason'])
        streamed.chunkBars=3
        streamed.memoryLimit=streamed._plan(4,[3,1],32,8).estimated_gpu_additional_bytes
        calls=source.calls
        with self.assertRaisesRegex(MemoryError,'not reduced automatically'):
            streamed(candidates)
        self.assertEqual(source.calls,calls)
        self.assertEqual(streamed.chunkBars,streamed._chunk_cap)
        calls=source.calls
        streamed.memoryLimit=1
        with self.assertRaises(MemoryError): streamed(candidates)
        self.assertEqual(source.calls,calls)
        streamed.memoryLimit=None;source.yielded=0
        with self.assertRaises(OptimizationCancelled):
            streamed(candidates,should_stop=lambda:source.yielded>=2)
        self.assertEqual(source.calls,source.closed)
        torch.testing.assert_close(streamed(candidates),expected,rtol=0,atol=0)
        source.gap=True
        with self.assertRaisesRegex(ValueError,'consecutive raw minutes'):
            streamed(candidates)
        self.assertEqual(source.calls,source.closed)
        source.gap=False
        source.group_key=lambda parameters:'fixed-input-family'
        def grouped(parameters,*,chunk_bars,should_stop=None):
            iterators=[source.iter_chunks(item,chunk_bars=chunk_bars,should_stop=should_stop) for item in parameters]
            try:
                yield from zip(*iterators)
            finally:
                for iterator in iterators: iterator.close()
        source.iter_group_chunks=grouped
        for buffers in (1,2):
            grouped_objective=SimulationObjective(space,None,configs,strategy_parameters=('scale',),market_stream=source,
                record_metrics=True,chunk_bars=4,buffer_count=buffers)
            torch.testing.assert_close(grouped_objective(candidates),expected,rtol=0,atol=0)
            self.assertEqual(grouped_objective.best_metrics,full.best_metrics)
            self.assertEqual(grouped_objective._best_rank,full._best_rank)
            self.assertEqual(grouped_objective.last_stream_diagnostics['analysis_group_width'],2)
            self.assertEqual(grouped_objective.last_stream_diagnostics['prepared_chunks'],4)
            self.assertEqual(grouped_objective.last_stream_diagnostics['consumed_chunks'],4)
            self.assertEqual(source.calls,source.closed)
            source.yielded=0
            with self.assertRaises(OptimizationCancelled):
                grouped_objective(candidates,should_stop=lambda:source.yielded>=2)
            self.assertEqual(source.calls,source.closed)
        extended_space=ParameterSpace((ParameterSpec('scale',.1,1.,decimals=2),
            ParameterSpec('factor',1,3,decimals=0,kind='analysis')),symbols)
        extended=torch.cat((candidates,torch.tensor([[.4,3.]],device='cuda',dtype=torch.float64)))
        baseline=SimulationObjective(extended_space,prices,configs,strategy_parameters=('scale',),analysis_builder=build)
        expected_extended=baseline(extended)
        wide=SimulationObjective(extended_space,None,configs,strategy_parameters=('scale',),market_stream=source,
            chunk_bars=4,buffer_count=1)
        torch.testing.assert_close(wide(extended),expected_extended,rtol=0,atol=0)
        self.assertEqual(wide.last_stream_diagnostics['analysis_group_width'],3)
        self.assertEqual(wide.last_stream_diagnostics['consumed_chunks'],4)
        wide._family_width=2
        wide.memoryLimit=wide._plan(5,[3,1,1],32,8).estimated_gpu_additional_bytes
        calls=source.calls
        with self.assertRaisesRegex(MemoryError,'not reduced automatically'):
            wide(extended)
        self.assertEqual(source.calls,calls)
        self.assertEqual(wide.last_stream_diagnostics['analysis_group_width'],3)
        wide.memoryLimit=None
        torch.testing.assert_close(wide(extended),expected_extended,rtol=0,atol=0)
        self.assertEqual(wide.last_stream_diagnostics['analysis_group_width'],3)
        self.assertEqual(wide.last_stream_diagnostics['consumed_chunks'],4)
        self.assertEqual(source.calls,source.closed)

    def test_unknown_strategy_retains_full_history_and_reports_why_it_cannot_split(self):
        from dataclasses import replace
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from research.core.simulation.gpu.strategies import target_strategy
        strategy=replace(target_strategy(),name='external_history_callback',continuation_safe=False)
        prices=torch.tensor([[[100.,101.,99.,100.]]*13],device='cuda')
        analysis=torch.tensor([[[1.,.5]]*13],device='cuda')
        space=ParameterSpace((ParameterSpec('scale',.1,1.),),('BTC',))
        candidates=torch.tensor([[.5],[.7]],device='cuda',dtype=torch.float64)
        simulator=GPUSimulator()
        objective=SimulationObjective(space,prices,[SymbolConfig()],strategy_parameters=('scale',),
            strategy=strategy,analysis=analysis,simulator=simulator,chunk_bars=4)
        with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as calls:
            expected=objective(candidates)
            self.assertEqual(calls.call_count,1)
            self.assertIs(calls.call_args.args[0],prices)
            self.assertNotIn('return_continuation',calls.call_args.kwargs)
        self.assertTrue(torch.isfinite(expected).any().item())
        self.assertEqual(objective.last_plan.window_count,1)
        objective.memoryLimit=1
        with self.assertRaisesRegex(MemoryError,'does not declare continuation_safe'):
            objective(candidates)
        with self.assertRaisesRegex(ValueError,'developer-declared continuation_safe'):
            simulator.evaluate(prices,analysis,[[.5]],[SymbolConfig()],strategy=strategy,
                precision=32,operation='optimization',return_continuation=True)

    def test_bounded_group_overlap_matches_serial_scores_winner_and_budget(self):
        from research.core.cli.gpu_market import build_sma_analysis
        from research.core.simulation.gpu.engine import SymbolConfig
        from test_gpu_analysis import marketRows, cudaTables
        table = cudaTables(marketRows(80),precision=32)['kline']
        raw = torch.stack((table,table.clone()))
        prices = raw[:,:,2:6].contiguous()
        symbols = ('BTC','ETH')
        configs = [SymbolConfig(allocation_ratio=.5),SymbolConfig(allocation_ratio=.5)]
        space = ParameterSpace((ParameterSpec('scale',.2,.6,decimals=2),
            ParameterSpec('nSamples',2,6,decimals=0,kind='analysis')),symbols)
        candidates = torch.tensor([[.4,3],[.5,5],[.3,3],[.6,2]],device='cuda',dtype=torch.float64)
        def objective(overlap):
            builder = build_sma_analysis(raw,prices,configs,symbols,128*1024*1024)
            self.addCleanup(builder.close)
            builder.overlap_safe = overlap
            if not overlap:
                builder.configure_parallelism(1)
            return SimulationObjective(space,prices,configs,strategy_parameters=('scale',),
                analysis_builder=builder,record_metrics=True)
        serial, parallel = objective(False),objective(True)
        expected = serial(candidates)
        actual = parallel(candidates)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(parallel.best_metrics,serial.best_metrics)
        self.assertEqual(parallel._best_rank,serial._best_rank)
        self.assertEqual((serial.last_plan.concurrent_groups,parallel.last_plan.concurrent_groups),(1,2))
        pool = parallel._streams
        self.assertEqual(len(pool),2)
        self.assertTrue(all(stream.device == prices.device for stream in pool))
        for repeat in range(3):
            torch.testing.assert_close(parallel(candidates),expected,rtol=0,atol=0)
            self.assertIs(parallel._streams,pool)
        # A different caller stream observes the previous call's completion,
        # while the objective continues using the same two evaluation streams.
        caller = torch.cuda.current_stream(prices.device)
        alternate = torch.cuda.Stream(device=prices.device)
        alternate.wait_stream(caller)
        with torch.cuda.stream(alternate):
            moved = parallel(candidates)
        caller.wait_stream(alternate)
        torch.testing.assert_close(moved,expected,rtol=0,atol=0)
        self.assertIs(parallel._streams,pool)
        fresh = SimulationObjective(space,prices,configs,strategy_parameters=('scale',),
            analysis_builder=parallel.analysisBuilder,record_metrics=True)
        torch.testing.assert_close(fresh(candidates),expected,rtol=0,atol=0)
        self.assertIs(fresh.execution_scope,parallel.execution_scope)
        self.assertIs(fresh._streams,pool)
        with self.assertRaisesRegex(ValueError,'CUDA price device'):
            parallel(candidates.cpu())
        limited = objective(True)
        limited.analysisBuilder.configure_parallelism(1)
        limited.memoryLimit = limited._plan(len(candidates),[2,1,1],32,8).estimated_gpu_additional_bytes
        with self.assertRaisesRegex(MemoryError,'not reduced automatically'):
            limited(candidates)
        self.assertEqual(limited.last_plan.concurrent_groups,2)
        limited.memoryLimit=None
        torch.testing.assert_close(limited(candidates),expected,rtol=0,atol=0)
        self.assertEqual(limited.last_plan.concurrent_groups,2)
        limited.memoryLimit = 1
        with self.assertRaises(MemoryError):
            limited(candidates)

    def test_momentum_search_inherits_limit_and_adaptive_without_partial_fills(self):
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        prices = torch.tensor([[[100,101,99,100],[101,102,100,101],
                                [102,103,100,102],[103,104,102,103]]],device='cuda',dtype=torch.float32)
        analysis = torch.tensor([[[0],[60],[120],[180]]],device='cuda',dtype=torch.float32)
        space = ParameterSpace((ParameterSpec('threshold',.005,.005,fixed=.005),
                                ParameterSpec('quantity',.1,.1,fixed=.1)),('BTCUSDT',))
        simulator = GPUSimulator()
        strategy = momentum_strategy()
        for order_type in ('LIMIT','ADAPTIVE'):
            with self.subTest(order_type=order_type):
                configs = [SymbolConfig(order_type=order_type)]
                objective = SimulationObjective(space,prices,configs,strategy_parameters=('threshold','quantity'),
                    analysis=analysis,strategy=strategy,simulator=simulator,record_metrics=True)
                result = ParameterOptimizer(space,objective,OptimizerConfig(max_steps=1),device='cuda').run()
                expected = simulator.evaluate(prices,analysis,[[.005,.1]],configs,strategy=strategy,
                    precision=32,record_events=True)
                events = expected.fill_events()
                self.assertTrue(events)
                self.assertEqual(events[0]['order_type'],'LIMIT')
                self.assertEqual(events[0]['price'],101)
                self.assertEqual(result.best_metrics['finalBalance'],float(expected.field('wallet_balance')[0]))
                self.assertEqual(result.best_score,float(score_results(expected)[0]))

    def test_partial_limit_search_forwards_fp64_liquidity_and_matches_winner(self):
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        prices, _ = self.market()
        configs = [SymbolConfig(order_type='LIMIT',quantity_precision=3)]
        analysis = torch.ones((1,prices.shape[1],2),device='cuda',dtype=torch.float32)
        liquidity = torch.tensor([[[.003,.001,0.]]*prices.shape[1]],device='cuda',dtype=torch.float64)
        space = ParameterSpace((ParameterSpec('scale',.2,.6,decimals=2),),('BTCUSDT',))
        simulator = GPUSimulator()
        common = dict(strategy_parameters=['scale'],analysis=analysis,simulator=simulator,
            precision=32,engine_precision=32,analysis_precision=32)
        for value in (None, 1, 'true'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'partial_limit_fills'):
                SimulationObjective(space,prices,configs,partial_limit_fills=value,**common)
        for invalid in (None,liquidity.to(torch.int64),liquidity[:,:,:2]):
            with self.assertRaisesRegex(ValueError,'floating liquidity'):
                SimulationObjective(space,prices,configs,partial_limit_fills=True,liquidity=invalid,**common)
        objective = SimulationObjective(space,prices,configs,partial_limit_fills=True,
            liquidity=liquidity,record_metrics=True,**common)
        with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as calls:
            result = ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=2,batch_size=3,max_steps=1),
                device='cuda').run()
        for call in calls.call_args_list:
            torch.testing.assert_close(call.kwargs['liquidity'],liquidity.float(),rtol=0,atol=0)
            self.assertIs(call.kwargs['partial_limit_fills'],True)
        best = [[result.best_parameters['strategy']['shared']['scale']]]
        expected = simulator.evaluate(prices,analysis,best,configs,precision=32,
            partial_limit_fills=True,liquidity=liquidity)
        self.assertEqual(result.best_metrics['finalBalance'],float(expected.field('wallet_balance')[0]))
        self.assertEqual(result.best_score,float(score_results(expected)[0]))
        legacy = SimulationObjective(space,prices,configs,**common)
        with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as calls:
            legacy(torch.tensor([[.4]],device='cuda',dtype=torch.float64))
        self.assertNotIn('partial_limit_fills',calls.call_args.kwargs)
        self.assertNotIn('liquidity',calls.call_args.kwargs)

    def test_sma_builder_parallel_history_matches_existing_cache_and_reuses_periods(self):
        from research.core.cli.gpu_market import build_sma_analysis
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu import indicator_batch
        from test_gpu_analysis import marketRows, cudaTables
        for bits in (32, 64):
            with self.subTest(precision=bits):
                table = cudaTables(marketRows(160, missing=True), precision=bits)['kline']
                raw = torch.stack((table, table.clone()))
                prices = raw[:, :, 2:6].contiguous()
                configs = [SymbolConfig(), SymbolConfig()]
                symbols = ('BTC', 'ETH')
                builder = build_sma_analysis(raw, prices, configs, symbols, 64*1024*1024)
                self.addCleanup(builder.close)
                references = [AnalysisCache({0:{'kline':raw[index]}},
                    {'price':config.price_precision,'quantity':config.quantity_precision,'quote':config.quote_precision},
                    precision=bits) for index,config in enumerate(configs)]
                for reference,periods in zip(references,((3,7),(5,))):
                    for period in periods:
                        reference.get(0,'SMA',{'nSamples':period})
                original = indicator_batch.launch_batch_kernel
                with mock.patch.object(indicator_batch, 'launch_batch_kernel', side_effect=original) as launch:
                    for periods in ((3,5), (7,5), (3,5)):
                        parameters = {symbol:{'nSamples':period} for symbol,period in zip(symbols,periods)}
                        actual = builder(parameters)
                        expected = []
                        for index,period in enumerate(periods):
                            sma = references[index].get(0,'SMA',{'nSamples':period})['SMA']
                            expected.append(torch.stack((torch.where(prices[index,:,3]>=sma,1.,-1.),
                                torch.isfinite(sma).to(prices.dtype)),dim=-1))
                        torch.testing.assert_close(actual,torch.stack(expected),rtol=0,atol=0)
                    # First call batches the two symbols, the second adds only
                    # BTC's new period, and the third reuses both histories.
                    self.assertEqual(launch.call_count,2)
                    self.assertEqual([len(call.args[3]) for call in launch.call_args_list],[2,1])

    def test_builder_workspace_is_reserved_before_evaluation(self):
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale',0,1),),('BTCUSDT',))
        def build(parameters):
            self.fail('Workspace guard must precede analysis preparation')
        build.workspace_bytes = 1024*1024
        objective = SimulationObjective(space,prices,configs,strategy_parameters=('scale',),
            analysis_builder=build,memory_limit_bytes=1024)
        with self.assertRaises(MemoryError):
            objective(torch.tensor([[.5]],device=prices.device))
        self.assertEqual(objective.last_plan.builder_workspace_bytes,1024*1024)

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA hardware is unavailable')

    def setUp(self):
        patch = mock.patch.object(precision, 'DATATYPE_PRECISION', 32)
        patch.start()
        self.addCleanup(patch.stop)

    def market(self):
        from research.core.simulation.gpu.engine import SymbolConfig
        closes = torch.tensor([100, 101, 102, 101, 103, 104, 105, 104], dtype = torch.float64, device = 'cuda')
        prices = torch.stack((closes, closes + 1, closes - 1, closes), dim = 1).unsqueeze(0)
        return prices, [SymbolConfig(quantity_precision = 3)]

    def testFp16SelectionReachesEngineWithSafeFp32InputsAndFp64Management(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.precision import require_precision
        try:
            require_precision('optimization',16)
        except RuntimeError as error:
            self.skipTest(str(error))
        prices,configs=self.market()
        analysis=torch.ones((1,prices.shape[1],2),device=prices.device,dtype=torch.float32)
        space=ParameterSpace((ParameterSpec('scale',.25,.75,decimals=2),),('BTCUSDT',))
        simulator=GPUSimulator()
        objective=SimulationObjective(space,prices,configs,strategy_parameters=['scale'],analysis=analysis,
            simulator=simulator,engine_precision=32,analysis_precision=16,strategy_parameter_precision=16,record_metrics=True)
        with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as evaluate:
            result=ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=2,batch_size=3,max_steps=1),
                device=prices.device,precision=16).run()
        self.assertGreater(result.evaluations,0)
        self.assertIsNotNone(result.best_metrics)
        for call in evaluate.call_args_list:
            self.assertEqual(call.kwargs['precision'],32)
            self.assertEqual(call.kwargs['analysis_precision'],32)
            self.assertEqual(call.kwargs['strategy_parameter_precision'],16)
            self.assertEqual(call.kwargs['operation'],'optimization')
            self.assertEqual(call.args[0].dtype,torch.float64)
            self.assertEqual(call.args[2].dtype,torch.float64)
        self.assertIs(type(result.best_score),float)


    def testTinyRealFp32SimulationSearchAndFixedAnalysis(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        prices, configs = self.market()
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        space = ParameterSpace((ParameterSpec('scale', 0.1, 0.8, decimals = 2),), ('BTCUSDT',))
        simulator = GPUSimulator()
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis = analysis, simulator = simulator)
        config = OptimizerConfig(seeker_points = 2, batch_size = 2, max_steps = 2, scoring_samples = 10)
        with mock.patch.object(simulator, 'evaluate', wraps = simulator.evaluate) as evaluate:
            result = ParameterOptimizer(space, objective, config, device = prices.device).run()
        self.assertTrue(torch.isfinite(torch.tensor(result.best_score)))
        self.assertGreater(result.evaluations, 0)
        for call in evaluate.call_args_list:
            self.assertLessEqual(len(call.args[2]), 2)
            self.assertEqual(call.args[2].dtype, torch.float64)
            self.assertEqual(call.args[1].shape, (1, prices.shape[1], 2))
            self.assertEqual(call.kwargs['precision'], 32)

    def testManagedMetricsComeFromScoredWinnerWithoutReevaluation(self):
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', .1, .9),), ('BTCUSDT',))
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device)
        calls = []
        def evaluate(prices, analysis, candidates, configs, **kwargs):
            self.assertEqual(candidates.dtype,torch.float64)
            calls.append(len(candidates))
            value = candidates[:, 0].double()
            fields = {'wallet_balance': 1000 + value * 100, 'log_growth': value / 100,
                'log_volatility': value / 1000, 'trade_volume': value * 10,
                'trade_count': value * 100, 'maximum_drawdown': value / 1000}
            return SimpleNamespace(field = fields.__getitem__)
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
            analysis = analysis, simulator = SimpleNamespace(evaluate = evaluate), record_metrics = True)
        config = OptimizerConfig(seeker_points = 2, batch_size = 3, max_steps = 3)
        def seeded(shape, *, device, dtype, generator):
            return torch.full(shape, .25, device = device, dtype = dtype)
        with mock.patch('torch.rand', side_effect = seeded):
            result = ParameterOptimizer(space, objective, config, device = prices.device).run()
        value = result.best_parameters['strategy']['shared']['scale']
        self.assertAlmostEqual(result.best_metrics['finalBalance'], 1000 + value * 100)
        self.assertAlmostEqual(result.best_metrics['growthRate'], value / 100)
        self.assertAlmostEqual(result.best_metrics['tradeVolume'], value * 10)
        self.assertEqual(sum(calls), result.evaluations)
        self.assertEqual(len(result.records), 3)
        self.assertTrue(all(a['score'] < b['score'] for a, b in zip(result.records, result.records[1:])))
        self.assertEqual(result.records[0]['repetitionIndex'], 0)
        self.assertEqual(result.records[-1]['score'], result.best_score)

    def testManagedCrossSlippageSearchUsesDepthAndExactWinningMetrics(self):
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        prices, _ = self.market()
        configs = [SymbolConfig(isolated=False, leverage=3, allocation_ratio=1)]
        depth = torch.full((1, prices.shape[1], 13), 1e9, device='cuda', dtype=torch.float32)
        depth[:, :, 12] = 0
        analysis = torch.ones((1, prices.shape[1], 2), device='cuda', dtype=torch.float32)
        space = ParameterSpace((ParameterSpec('scale', .2, .6, decimals=2),), ('BTCUSDT',))
        simulator = GPUSimulator()
        objective = SimulationObjective(space, prices, configs, strategy_parameters=['scale'],
            analysis=analysis, simulator=simulator, depth=depth, consider_slippage=True, record_metrics=True)
        with mock.patch.object(simulator,'evaluate',wraps=simulator.evaluate) as calls:
            result = ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=2,batch_size=3,max_steps=1),device='cuda').run()
        self.assertGreater(result.evaluations,0)
        for call in calls.call_args_list:
            self.assertIs(call.kwargs['depth'],depth)
            self.assertTrue(call.kwargs['consider_slippage'])
        best = torch.tensor([[result.best_parameters['strategy']['shared']['scale']]],device='cuda')
        expected = simulator.evaluate(prices,analysis,best,configs,precision=32,depth=depth,consider_slippage=True)
        self.assertEqual(result.best_metrics['finalBalance'],float(expected.field('wallet_balance')[0]))
        self.assertEqual(result.best_score,float(score_results(expected)[0]))

    def testFp64ManagedFixedValueReachesSimulatorUnchangedWhileExecutionIsFp32(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        prices, configs = self.market()
        fixed = .5000000001
        space = ParameterSpace((ParameterSpec('scale', 0, 1, decimals = 10, fixed = fixed),), ('BTCUSDT',))
        simulator = GPUSimulator()
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis = analysis, simulator = simulator)
        candidates = torch.tensor([[fixed]], device = prices.device, dtype = torch.float64)
        with mock.patch.object(simulator, 'evaluate', wraps = simulator.evaluate) as evaluate:
            scores = objective(candidates)
            result = ParameterOptimizer(space, objective, device = prices.device).run()
        self.assertEqual(scores.dtype, torch.float64)
        self.assertEqual(float(candidates[0, 0]), fixed)
        self.assertEqual(result.best_parameters['strategy']['shared']['scale'], fixed)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[2].dtype, torch.float64)
            self.assertEqual(float(call.args[2][0, 0]), fixed)
            self.assertEqual(call.kwargs['precision'], 32)

    def testNeighborSimulationBatchesPreserveRealScoresGradientsAndCustomObjectiveOrder(self):
        from dataclasses import replace
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import target_strategy
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', .1, .9, decimals = 1),
                                ParameterSpec('unused', 0, 1, decimals = 1),
                                ParameterSpec('fixed', 0, 1, decimals = 2, fixed = .25)), ('BTCUSDT',))
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        strategy = replace(target_strategy(), name = 'neighbor_test', parameter_count = 3)
        count, families = 3, 5
        total = count * families
        permutation = [family * count + seeker for seeker in range(count) for family in range(families)]
        for batchSize in (1, 4, 17, 64):
            config = OptimizerConfig(seeker_points = count, batch_size = batchSize, max_steps = 2, scoring_samples = 10)
            observed = {}
            results = {}
            for adjacent in (False, True):
                simulator = GPUSimulator()
                objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale', 'unused', 'fixed'],
                                                analysis = analysis, strategy = strategy, simulator = simulator)
                rows = []
                original = simulator.evaluate
                def evaluate(*args, **kwargs):
                    self.assertLessEqual(len(args[2]), batchSize)
                    self.assertEqual(args[1].shape, (1, prices.shape[1], 2))
                    rows.append(args[2].detach().cpu().clone())
                    return original(*args, **kwargs)
                # A custom wrapper deliberately retains the original family
                # order while calling the same production CUDA simulation.
                selected = objective if adjacent else lambda values: objective(values)
                with mock.patch.object(simulator, 'evaluate', side_effect = evaluate):
                    results[adjacent] = ParameterOptimizer(space, selected, config, device = prices.device).run()
                observed[adjacent] = torch.cat(rows)
            with self.subTest(batch_size = batchSize):
                self.assertEqual(results[True], results[False])
                self.assertEqual(len(observed[True]), results[True].evaluations)
                for step in range(config.max_steps):
                    legacy = observed[False][step * total:(step + 1) * total]
                    neighbors = observed[True][step * total:(step + 1) * total]
                    torch.testing.assert_close(neighbors, legacy[permutation], rtol = 0, atol = 0)
                # Identical next-step probes and final population also check
                # that canonical scoreGrid mapping retained the same gradient.
                torch.testing.assert_close(observed[True][config.max_steps * total:],
                                           observed[False][config.max_steps * total:], rtol = 0, atol = 0)
                self.assertTrue(bool((observed[True][:, 2] == .25).all()))

    def testNeighborBatchesPreserveCanonicalTiesClampedBoundsAndSplitFamilies(self):
        from dataclasses import replace
        from research.core.simulation.gpu.strategies import target_strategy
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('x', 0, 1, decimals = 1),
                                ParameterSpec('y', 0, 1, decimals = 1)), ('BTCUSDT',))
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        strategy = replace(target_strategy(), name = 'tie_test', parameter_count = 2)
        population = [[.1, .2], [1., .8]]
        for batchSize in (1, 3, 7, 16):
            results, observed = {}, {}
            for adjacent in (False, True):
                rows = []
                def evaluate(prices, analysis, candidates, configs, **kwargs):
                    self.assertLessEqual(len(candidates), batchSize)
                    self.assertTrue(bool(((candidates >= 0) & (candidates <= 1)).all()))
                    rows.append(candidates.detach().cpu().clone())
                    # Base seeker 1 has canonical priority over seeker 0's +x
                    # probe, but the neighbor schedule executes the probe first.
                    first = candidates.new_tensor([1., .8])
                    second = candidates.new_tensor([.2, .2])
                    tie = (candidates == first).all(dim = 1) | (candidates == second).all(dim = 1)
                    balance = torch.where(tie, 2000., 1000.).double()
                    fields = {'wallet_balance': balance, 'log_growth': torch.zeros_like(balance),
                              'log_volatility': torch.zeros_like(balance), 'trade_volume': torch.ones_like(balance),
                              'maximum_drawdown': torch.zeros_like(balance)}
                    return SimpleNamespace(field = fields.__getitem__)
                objective = SimulationObjective(space, prices, configs, strategy_parameters = ['x', 'y'],
                                                analysis = analysis, strategy = strategy,
                                                simulator = SimpleNamespace(evaluate = evaluate))
                selected = objective if adjacent else lambda values: objective(values)
                config = OptimizerConfig(seeker_points = 2, batch_size = batchSize, max_steps = 1)
                def seeded(shape, *, device, dtype, generator):
                    self.assertEqual(tuple(shape), (2, 2))
                    return torch.tensor(population, device = device, dtype = dtype)
                with mock.patch('torch.rand', side_effect = seeded):
                    results[adjacent] = ParameterOptimizer(space, selected, config, device = prices.device).run()
                observed[adjacent] = torch.cat(rows)
            with self.subTest(batch_size = batchSize):
                self.assertEqual(results[True], results[False])
                self.assertEqual(results[True].best_parameters['strategy']['shared'], {'x': 1., 'y': .8})
                self.assertEqual(results[True].evaluations, 12)
                permutation = [family * 2 + seeker for seeker in range(2) for family in range(5)]
                torch.testing.assert_close(observed[True][:10], observed[False][:10][permutation], rtol = 0, atol = 0)

    def testNeighborScheduleCancellationStopsBeforeAnotherBoundedBatch(self):
        from dataclasses import replace
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import target_strategy
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', .1, .9), ParameterSpec('unused', 0, 1)), ('BTCUSDT',))
        simulator = GPUSimulator()
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        strategy = replace(target_strategy(), name = 'cancel_neighbors', parameter_count = 2)
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale', 'unused'],
                                        analysis = analysis, strategy = strategy, simulator = simulator)
        stopped = []
        original = simulator.evaluate
        def evaluate(*args, **kwargs):
            self.assertLessEqual(len(args[2]), 3)
            result = original(*args, **kwargs)
            stopped.append(True)
            return result
        with mock.patch.object(simulator, 'evaluate', side_effect = evaluate) as called:
            with self.assertRaises(OptimizationCancelled):
                ParameterOptimizer(space, objective, OptimizerConfig(seeker_points = 2, batch_size = 3),
                                     device = prices.device).run(should_stop = lambda: bool(stopped))
        self.assertEqual(called.call_count, 1)

    def testVariableAnalysisSearchKeepsFamilyOrderAndBuilderWork(self):
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', .1, .9, decimals = 1),
                                ParameterSpec('period', 2, 4, decimals = 0, kind = 'analysis')), ('BTCUSDT',))
        config = OptimizerConfig(seeker_points = 3, batch_size = 4, max_steps = 1)
        observed, builders, results = {}, {}, {}
        for direct in (False, True):
            incoming, built = [], []
            def builder(parameters):
                built.append(parameters)
                analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
                analysis[:, :, 1] = parameters['BTCUSDT']['period'] / 4
                return analysis
            class RecordedObjective(SimulationObjective):
                def __call__(self, values, *, should_stop = None):
                    incoming.append(values.detach().cpu().clone())
                    selfTest.assertLessEqual(len(values), config.batch_size)
                    return super().__call__(values, should_stop = should_stop)
            selfTest = self
            objective = RecordedObjective(space, prices, configs, strategy_parameters = ['scale'], analysis_builder = builder)
            selected = objective if direct else lambda values: objective(values)
            results[direct] = ParameterOptimizer(space, selected, config, device = prices.device).run()
            observed[direct] = torch.cat(incoming)
            builders[direct] = built
        self.assertEqual(results[True], results[False])
        torch.testing.assert_close(observed[True], observed[False], rtol = 0, atol = 0)
        self.assertEqual(builders[True], builders[False])

    def testAnalysisParametersAreGroupedWithoutCandidateHistoryExpansion(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', 0.1, 0.9, decimals = 2),
                                ParameterSpec('target', 0.1, 0.9, decimals = 2, kind = 'analysis')),
                               ('BTCUSDT',))
        calls = []

        def build(parameters):
            calls.append(parameters)
            analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
            analysis[:, :, 1] = parameters['BTCUSDT']['target']
            return analysis

        simulator = GPUSimulator()
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis_builder = build, simulator = simulator)
        candidates = torch.tensor([[0.2, 0.5], [0.4, 0.5], [0.2, 0.8], [0.7, 0.5]],
                                   device = prices.device, dtype = torch.float32)
        with mock.patch.object(simulator, 'evaluate', wraps = simulator.evaluate) as evaluate:
            with mock.patch('torch.unique', side_effect = AssertionError('Repeated GPU group scans are forbidden')):
                with mock.patch('torch.nonzero', side_effect = AssertionError('Repeated GPU masks are forbidden')):
                    scores = objective(candidates)
        self.assertEqual(len(calls), 2)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(sorted(len(call.args[2]) for call in evaluate.call_args_list), [1, 3])
        self.assertEqual(objective.last_plan.analysis_groups, 2)
        self.assertEqual(objective.last_plan.largest_group, 3)
        for index in range(len(candidates)):
            torch.testing.assert_close(scores[index:index + 1], objective(candidates[index:index + 1]))

    def testOptimizerCancellationStopsBetweenAnalysisGroups(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', 0, 1, fixed = 0.5),
                                ParameterSpec('target', 0.1, 0.9, kind = 'analysis')), ('BTCUSDT',))
        stopped, built = [], []

        def builder(parameters):
            built.append(parameters)
            return torch.ones((1, prices.shape[1], 2), device = prices.device)

        simulator = GPUSimulator()
        original = simulator.evaluate

        def evaluate(*args, **kwargs):
            result = original(*args, **kwargs)
            stopped.append(True)
            return result

        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis_builder = builder, simulator = simulator)
        with mock.patch.object(simulator, 'evaluate', side_effect = evaluate) as called:
            with self.assertRaises(OptimizationCancelled):
                ParameterOptimizer(space, objective, OptimizerConfig(seeker_points = 2),
                                     device = prices.device).run(should_stop = lambda: bool(stopped))
        self.assertEqual(called.call_count, 1)
        self.assertEqual(len(built), 1)

    def testBuilderReceivesCancellationAndMemoryBudgetPreventsAnalysisAllocation(self):
        from research.core.simulation.gpu.engine import GPUSimulator
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', 0, 1, fixed = 0.5),), ('BTCUSDT',))
        stopped = []

        def builder(parameters, *, should_stop = None):
            self.assertIsNotNone(should_stop)
            stopped.append(True)
            if should_stop():
                raise OptimizationCancelled('Stopped inside builder')
            self.fail('Builder did not receive the active cancellation callback')

        simulator = GPUSimulator()
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis_builder = builder, simulator = simulator)
        with mock.patch.object(simulator, 'evaluate') as evaluate:
            with self.assertRaisesRegex(OptimizationCancelled, 'inside builder'):
                ParameterOptimizer(space, objective, device = prices.device).run(should_stop = lambda: bool(stopped))
            evaluate.assert_not_called()
        build = mock.Mock()
        limited = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                      analysis_builder = build, memory_limit_bytes = 1)
        self.assertNotIn('execution_scope',build._mock_children)
        with self.assertRaisesRegex(MemoryError, 'Estimated additional CUDA allocation'):
            limited(torch.tensor([[0.5]], device = prices.device))
        build.assert_not_called()

    def testDistinct52000AnalysisPlanIsAvailableBeforeAnyHistoryIsBuilt(self):
        prices, configs = self.market()
        space = ParameterSpace((ParameterSpec('scale', 0, 1, fixed = 0.5),
                                ParameterSpec('period', 0, 51999, decimals = 0, kind = 'analysis')), ('BTCUSDT',))
        candidates = torch.stack((torch.full((52000,), 0.5, device = prices.device),
                                   torch.arange(52000, device = prices.device, dtype = torch.float32)), dim = 1)
        plans = []
        build = mock.Mock()
        objective = SimulationObjective(space, prices, configs, strategy_parameters = ['scale'],
                                        analysis_builder = build, plan_callback = plans.append)
        self.assertNotIn('execution_scope',build._mock_children)
        with self.assertRaises(OptimizationCancelled):
            objective(candidates, should_stop = lambda: bool(plans))
        build.assert_not_called()
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].analysis_groups, 52000)
        self.assertEqual(plans[0].candidate_count, 52000)
        self.assertEqual(plans[0].largest_group, 1)
        self.assertEqual(plans[0].analysis_bar_evaluations, 52000 * prices.shape[1])
        self.assertLess(plans[0].estimated_gpu_additional_bytes, 52000 * plans[0].analysis_tensor_bytes)

    def test52000ValidFp32CandidatesWith26ParametersAndOneFixedValue(self):
        from dataclasses import replace
        from research.core.simulation.gpu.strategies import target_strategy
        prices, configs = self.market()
        names = [f'p{index}' for index in range(26)]
        specs = [ParameterSpec(name, 0.1, 0.9, fixed = 0.5 if index == 25 else None)
                  for index, name in enumerate(names)]
        space = ParameterSpace(specs, ('BTCUSDT',))
        strategy = replace(target_strategy(), name = 'target26', parameter_count = 26)
        candidates = torch.full((52000, 26), 0.5, device = prices.device, dtype = torch.float32)
        candidates[:, 0] = torch.linspace(0.1, 0.9, 52000, device = prices.device)
        analysis = torch.ones((1, prices.shape[1], 2), device = prices.device, dtype = torch.float32)
        objective = SimulationObjective(space, prices, configs, strategy_parameters = names,
                                        analysis = analysis, strategy = strategy)
        scores = objective(candidates)
        self.assertEqual(scores.shape, (52000,))
        self.assertEqual(scores.dtype, torch.float64)
        self.assertTrue(bool(torch.isfinite(scores).all()))
        self.assertTrue(bool((scores > 0).all()))
        self.assertEqual(objective.last_plan.analysis_groups, 1)
