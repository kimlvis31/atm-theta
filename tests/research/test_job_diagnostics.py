"""Memory-only Research diagnostics checks; no job files, IPC, or CUDA work.

Run through tests/run_tests.py test_job_diagnostics. CPU optimizer/trainer
calculations are compared with diagnostics OFF/ON using their real methods.
"""
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from common import diagnostics
from research.core.simulation import job_diagnostics as jobs
from research.core.optimization.parameter_optimizer import (
    OptimizationCancelled, OptimizerConfig, ParameterOptimizer, ParameterSpace, ParameterSpec)
from test_safetensors_training import modelData, trainerFor


class JobDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        for name in ('observe', 'incident', 'recover'):
            selected = patch.object(diagnostics, name,
                side_effect=lambda *args, _name=name, **kwargs: self.calls.append((_name, args, kwargs)))
            selected.start()
            self.addCleanup(selected.stop)

    def test_disabled_stage_preserves_result_without_memory_queries(self):
        marker = object()
        @jobs.job_stage('simulation_test')
        def work():
            return marker
        with patch.object(diagnostics, 'enabled', return_value=False), patch.object(jobs, '_memory') as memory:
            self.assertIs(work(), marker)
        memory.assert_not_called()
        self.assertFalse(self.calls)

    def test_stage_preserves_exception_and_exports_only_error_class(self):
        error = ValueError('private model / account / data / order contents')
        @jobs.job_stage('training_test')
        def work():
            raise error
        with patch.object(diagnostics, 'enabled', return_value=True), patch.object(jobs, '_memory', return_value={}):
            with self.assertRaises(ValueError) as caught:
                work()
        self.assertIs(caught.exception, error)
        self.assertNotIn('private model', repr(self.calls))
        self.assertTrue(any(args[0] == 'research_job_error' and tags.get('reason') == 'ValueError'
                            for _, args, tags in self.calls))

    def test_boundary_sample_peak_and_process_peak_are_separate_and_finish_is_once(self):
        with patch.object(diagnostics, 'enabled', return_value=True), \
             patch.object(jobs, '_memory', side_effect=[
                 {'rss_sample_bytes': 100, 'process_lifetime_rss_peak_bytes': 1000},
                 {'rss_sample_bytes': 300, 'process_lifetime_rss_peak_bytes': 1000},
                 {'rss_sample_bytes': 200, 'process_lifetime_rss_peak_bytes': 1000},
                 {'rss_sample_bytes': 200, 'process_lifetime_rss_peak_bytes': 1000}]):
            observed = jobs.JobDiagnostics('simulation', 'CPU')
            observed.transition('replay')
            observed.interval('replay', 2_000_000, 4)
            # interval also samples; finish reads one further boundary.
            observed.finish()
            observed.finish()
        peaks = {args[0]: (args[1], tags['reason']) for _, args, tags in self.calls
                 if args[0] in ('research_rss_sample_bytes', 'research_process_lifetime_rss_peak_bytes')}
        self.assertEqual(peaks['research_rss_sample_bytes'], (300, 'boundary_samples'))
        self.assertEqual(peaks['research_process_lifetime_rss_peak_bytes'], (1000, 'process_lifetime'))
        finished = [item for item in self.calls if item[1][0] == 'research_job_finished']
        self.assertEqual(len(finished), 1)
        self.assertEqual(observed.units, 4)

    def test_gpu_allocator_read_does_not_initialize_synchronize_reset_or_empty_cache(self):
        cuda = SimpleNamespace(is_initialized=Mock(return_value=True),
            max_memory_allocated=Mock(return_value=600), memory_allocated=Mock(return_value=400),
            synchronize=Mock(side_effect=AssertionError('No synchronization')),
            reset_peak_memory_stats=Mock(side_effect=AssertionError('No reset')),
            empty_cache=Mock(side_effect=AssertionError('No memory policy change')),
            init=Mock(side_effect=AssertionError('No initialization')))
        with patch.dict(sys.modules, {'torch': SimpleNamespace(cuda=cuda)}):
            values = jobs._memory('GPU', 'cuda:1')
        self.assertEqual(values['cuda_allocator_peak_bytes'], 600)
        cuda.max_memory_allocated.assert_called_once_with('cuda:1')
        cuda.synchronize.assert_not_called()
        cuda.reset_peak_memory_stats.assert_not_called()
        cuda.empty_cache.assert_not_called()
        cuda.init.assert_not_called()

    def test_unavailable_memory_is_classified_without_zero_peak_or_lost_result(self):
        @jobs.job_stage('simulation_test')
        def work():
            return 123
        with patch.object(diagnostics, 'enabled', return_value=True), patch.object(jobs, '_memory', side_effect=OSError('private path')):
            self.assertEqual(work(), 123)
        self.assertTrue(any(args[0] == 'research_memory_unavailable' for _, args, _ in self.calls))
        self.assertFalse(any(args[0].endswith('peak_bytes') for _, args, _ in self.calls))
        self.assertNotIn('private path', repr(self.calls))

    def test_real_cpu_optimizer_is_identical_off_and_on_with_existing_seed(self):
        space = ParameterSpace((ParameterSpec('private_parameter', -1, 1, decimals=3),), ('OTHERUSDT',))
        config = OptimizerConfig(seeker_points=2, batch_size=2, max_steps=2,
                                 repetitions=1, scoring_samples=1, seed=1729)
        objective = lambda values: -(values[:, 0]-.25).square()
        results = []
        with patch.object(jobs, '_memory', return_value={'rss_sample_bytes': 100}):
            for enabled in (False, True):
                with patch.object(diagnostics, 'enabled', return_value=enabled):
                    results.append(ParameterOptimizer(space, objective, config, device='cpu').run())
        self.assertEqual(results[0], results[1])
        processed = [args[1] for _, args, tags in self.calls
                     if args[0] == 'research_processed_units' and tags.get('type') == 'optimization_search']
        self.assertEqual(processed, [results[1].evaluations])
        self.assertNotIn('private_parameter', repr(self.calls))

    def test_optimizer_cancellation_remains_cancellation(self):
        space = ParameterSpace((ParameterSpec('x', 0, 1),), ('OTHERUSDT',))
        with patch.object(diagnostics, 'enabled', return_value=True), patch.object(jobs, '_memory', return_value={}):
            with self.assertRaises(OptimizationCancelled):
                ParameterOptimizer(space, lambda value: value[:, 0], device='cpu').run(should_stop=lambda: True)
        self.assertTrue(any(args[0] == 'research_job_finished' and tags.get('result') == 'cancelled'
                            for _, args, tags in self.calls))
        self.assertFalse(any(name == 'incident' for name, _, _ in self.calls))

    def test_cpu_training_data_hook_preserves_weights_precision_and_batch_execution(self):
        data = modelData('MLP')
        rows = torch.tensor([[0., .1, .2, .3, .4], [1., .4, .3, .2, .1]])
        states = []
        with patch.object(jobs, '_memory', return_value={'rss_sample_bytes': 100}):
            for enabled in (False, True):
                with patch.object(diagnostics, 'enabled', return_value=enabled):
                    trainer = trainerFor(data, device='cpu', trainingPrecision=32)
                    try:
                        trainer.setOptimizer(.01, dict(type='Adam', params={}))
                        trainer.setLossFunction(dict(type='BCE', params={}))
                        trainer.loadDataSet(rows, 2, shuffle=False)
                        before = len(self.calls)
                        trainer.trainOnBatch()
                        self.assertEqual(len(self.calls), before)
                        self.assertEqual(trainer.trainingPrecision, 32)
                        states.append({key: value.detach().clone() for key, value in trainer.model.state_dict().items()})
                    finally:
                        trainer.close()
        self.assertEqual(states[0].keys(), states[1].keys())
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
