"""Offline Windows CPU inference comparison; expensive runs are explicitly opt-in."""
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]


class AnalyzerCPUTests(unittest.TestCase):
    def test_metadata_hint_does_not_import_torch(self):
        if os.environ.get('ATM_ANALYZER_CPU_IMPORT_CHECK') == '1':
            self.assertNotIn('torch', sys.modules)
            from live.core.market_analysis.analyzer_allocator import _cpuModelWeights
            code = 'ATM_PAPER_FIXTURE_CNN_INTERVAL_CPU'
            _cpuModelWeights({'cpu': SimpleNamespace(configuration = {
                0: {'NNA_Master': True, 'NNA_0_LineActive': True, 'NNA_0_NeuralNetworkCode': code}})})
            self.assertNotIn('torch', sys.modules)
            return
        environment = dict(os.environ, ATM_ANALYZER_CPU_IMPORT_CHECK = '1')
        environment.pop('ATM_ANALYZER_CPU_BENCH', None)
        environment.pop('ATM_ANALYZER_CPU_POLICY', None)
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'tests/run_tests.py'), 'test_analyzer_cpu'],
                                cwd = ROOT, env = environment, capture_output = True, text = True, timeout = 30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_configuration_is_scoped_to_explicit_child_startup(self):
        from live.core.market_analysis.analyzer_pool import configureCPUInference
        fake = Mock()
        environment = dict(os.environ)
        with patch.dict(os.environ), patch.dict(sys.modules, {'torch': fake}):
            configureCPUInference()
            self.assertEqual(os.environ['KMP_BLOCKTIME'], '0')
            self.assertEqual(os.environ['OMP_WAIT_POLICY'], 'PASSIVE')
            fake.set_num_threads.assert_called_once_with(1)
            fake.set_num_interop_threads.assert_called_once_with(1)
        self.assertEqual(dict(os.environ), environment)

    def test_cpu_policy_is_deferred_until_first_local_load(self):
        from live.core.market_analysis import analyzer_pool
        fake = Mock()
        with patch.dict(os.environ), patch.dict(sys.modules, {'torch': fake}), \
             patch.object(analyzer_pool, '_cpuInferencePending', False), \
             patch('builtins.__import__', wraps = __import__) as importModule:
            analyzer_pool.prepareCPUInference()
            self.assertFalse(any(call.args[0] == 'torch' for call in importModule.call_args_list))
            self.assertTrue(analyzer_pool._cpuInferencePending)
            self.assertEqual(os.environ['KMP_BLOCKTIME'], '0')
            self.assertEqual(os.environ['OMP_WAIT_POLICY'], 'PASSIVE')
            fake.set_num_threads.assert_not_called()
            fake.set_num_interop_threads.assert_not_called()

            analyzer_pool.configurePendingCPUInference()
            self.assertFalse(analyzer_pool._cpuInferencePending)
            fake.set_num_threads.assert_called_once_with(1)
            fake.set_num_interop_threads.assert_called_once_with(1)

            analyzer_pool.configurePendingCPUInference()
            fake.set_num_threads.assert_called_once_with(1)
            fake.set_num_interop_threads.assert_called_once_with(1)

    def test_cpu_inference_comparison(self):
        policy = os.environ.get('ATM_ANALYZER_CPU_POLICY')
        if policy is None:
            if os.environ.get('ATM_ANALYZER_CPU_BENCH') != '1':
                self.skipTest('Set ATM_ANALYZER_CPU_BENCH=1 for native offline CPU measurements')
            policies = (('current', 'selected', 'current', 'selected')
                        if os.environ.get('ATM_ANALYZER_CPU_COMPARE') == '1'
                        else ('current', '1', '2', '4', '1-passive', '2-passive', '4-passive'))
            observations = []
            # Each policy starts before torch is imported, as a real spawned Analyzer does.
            for selected in policies:
                environment = dict(os.environ, ATM_ANALYZER_CPU_POLICY = selected)
                if selected.endswith('-passive'):
                    environment.update(KMP_BLOCKTIME = '0', OMP_WAIT_POLICY = 'PASSIVE')
                result = subprocess.run([sys.executable, '-B', str(ROOT / 'tests/run_tests.py'),
                                         'test_analyzer_cpu'], cwd = ROOT, env = environment,
                                        capture_output = True, text = True, timeout = 180)
                print(result.stdout, end = '', flush = True)
                self.assertEqual(result.returncode, 0, result.stderr)
                observations.extend(json.loads(line.removeprefix('CPU_BENCH '))
                                    for line in result.stdout.splitlines() if line.startswith('CPU_BENCH '))
            for item in observations:
                reference = next(value for value in observations
                                 if (value['symbol'], value['path']) == (item['symbol'], item['path']))
                self.assertEqual(item['output'], reference['output'])
                self.assertEqual(item['score'], reference['score'])
            if 'selected' in policies:
                for symbol in ('BTCUSDT', 'ETCUSDT'):
                    for path in ('primary', 'full'):
                        values = {policy: [value for item in observations
                                  if item['symbol'] == symbol and item['path'] == path and item['policy'] == policy
                                  for value in item['elapsed_samples_ns']] for policy in ('current', 'selected')}
                        report = {'symbol': symbol, 'path': path, 'count': len(values['current'])}
                        for metric, function in (('mean', statistics.mean), ('median', statistics.median)):
                            before, after = (function(values[policy]) for policy in ('current', 'selected'))
                            report.update({metric + '_before_ns': before, metric + '_after_ns': after,
                                           metric + '_change_pct': (after / before - 1) * 100})
                            self.assertLess(after, before * 1.1, report)
                        print('CPU_COMPARE ' + json.dumps(report), flush = True)
            return

        if policy == 'selected':
            from live.core.market_analysis.analyzer_pool import configureCPUInference
            configureCPUInference()
        import torch
        from common import auxiliaries, constants
        from common.market_analysis.combined_analysis import CombinedAnalysis
        from common.neural_networks.features import buildInputTensor, evaluateNNA
        from common.neural_networks.inference import createInferenceModel
        from common.neural_networks.model_store import loadInferenceData

        if policy not in ('current', 'selected'):
            torch.set_num_threads(int(policy.split('-')[0]))
            torch.set_num_interop_threads(1)
        timestamp = 1797292800
        for symbol, network, scope in (('BTCUSDT', 'CNN', 'interval'), ('ETCUSDT', 'RNN', 'combined')):
            code = 'ATM_PAPER_FIXTURE_' + network + '_' + scope.upper() + '_CPU'
            stored = loadInferenceData(ROOT, code)
            self.assertIsNotNone(stored, 'Existing approved paper fixture is required: ' + code)
            model = createInferenceModel(stored)
            raw, aggregated = {'kline': {}}, {0: {'MMACD': {}}, 1: {'kline': {}}}
            ticks = list(reversed(auxiliaries.getTimestampList_byNTicks(0, timestamp, 8)))
            for index, tick in enumerate(ticks):
                row = [0.] * (max(value for name, value in vars(constants).items()
                                 if name.startswith('KLINDEX_') and type(value) is int) + 1)
                for field in ('OPENPRICE', 'HIGHPRICE', 'LOWPRICE', 'CLOSEPRICE', 'VOLBASE', 'VOLQUOTE'):
                    row[getattr(constants, 'KLINDEX_' + field)] = 100. + index * 0.5
                raw['kline'][tick] = row
                aggregated[0]['MMACD'][tick] = {'MSDELTA_ABSMAREL': 0.1 + index * 0.01}
            for index, tick in enumerate(reversed(auxiliaries.getTimestampList_byNTicks(1, timestamp, 8))):
                aggregated[1]['kline'][tick] = list(row)
                aggregated[1]['kline'][tick][constants.KLINDEX_CLOSEPRICE] = 100. + index * 0.5
            tensor = buildInputTensor(model.getInputs(), model.getNKlines(), timestamp, raw, aggregated)
            self.assertIsNotNone(tensor)
            reference = model.forward(tensor).clone()
            expectedScore = evaluateNNA(model, timestamp, raw, aggregated, {}, 0.5, 2)
            clock = 0
            engine = None
            if scope == 'combined':
                engine = CombinedAnalysis({'NNA_0': {'analysisType': 'NNA', 'nnCode': code, 'alpha': 0.5, 'beta': 2}},
                                          {0: {'MMACD': {}}, 1: {}}, {code: model}, {})

            def primary():
                return model.forward(tensor)

            def full():
                nonlocal clock
                clock += 1
                raw['kline'][ticks[-1]] = list(raw['kline'][ticks[-1]])
                raw['kline'][ticks[-1]][constants.KLINDEX_CLOSEPRICE] = 103.5 + (clock % 2) * 0.001
                if engine is None:
                    return evaluateNNA(model, timestamp, raw, aggregated, {}, 0.5, 2)
                aggregated[0]['MMACD'][ticks[-1]] = {'MSDELTA_ABSMAREL': 0.17 + (clock % 2) * 0.001}
                return engine.update(timestamp, float(clock), raw, aggregated)['combined_NNA_0_NNA']

            for _ in range(4):
                primary()
                self.assertEqual(full(), evaluateNNA(model, timestamp, raw, aggregated, {}, 0.5, 2))
            samples = {'primary': [], 'full': []}
            cpu = {'primary': [], 'full': []}
            for repeat in range(9):
                for name in (('primary', 'full') if repeat % 2 == 0 else ('full', 'primary')):
                    operation = primary if name == 'primary' else full
                    cpuStart, start = time.process_time_ns(), time.perf_counter_ns()
                    for _ in range(120):
                        output = operation()
                    samples[name].append((time.perf_counter_ns() - start) / 120)
                    cpu[name].append((time.process_time_ns() - cpuStart) / 120)
                    if name == 'primary':
                        torch.testing.assert_close(output, reference, rtol = 1e-6, atol = 1e-7)
                    else:
                        self.assertEqual(output, evaluateNNA(model, timestamp, raw, aggregated, {}, 0.5, 2))
            for name in samples:
                print('CPU_BENCH ' + json.dumps({'policy': policy, 'symbol': symbol, 'path': name,
                    'threads': torch.get_num_threads(), 'interop': torch.get_num_interop_threads(),
                    'platform': platform.platform(), 'samples': len(samples[name]), 'calls': len(samples[name]) * 120,
                    'elapsed_samples_ns': samples[name], 'cpu_samples_ns': cpu[name],
                    'mean_ns': statistics.mean(samples[name]), 'median_ns': statistics.median(samples[name]),
                    'cpu_mean_ns': statistics.mean(cpu[name]), 'output': reference.tolist(), 'score': expectedScore}), flush = True)
