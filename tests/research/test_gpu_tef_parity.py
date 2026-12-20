"""Installed TEF CPU references versus CUDA callbacks and execution.

Run only through tests/run_tests.py. Private Python/CUDA is never copied into
test fixtures; the reference is the actual installed original module.
"""
import ctypes
import importlib.util
import math
from pathlib import Path
import unittest

import torch

from research.core.simulation.gpu.tef import ScalarTEF, TEF_NAMES, _feature
from research.core.simulation.gpu.strategy_registry import load_registry
from research.core.simulation.gpu.strategy_precision import require_strategy_precision
from research.core.simulation.gpu.precision import strategy_precision_source
from research.core.simulation.gpu.runtime import compile_kernel


_PROJECT = Path(__file__).resolve().parents[2]
_ROOT = _PROJECT / 'sys/data/common/trading_strategies/tef/functions'


def _load(name):
    spec = importlib.util.spec_from_file_location('_tef_cpu_reference_' + name, _ROOT / ('teff_' + name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(model, count=72):
    result = []
    for index in range(count):
        close = 100 + math.sin(index * .35) * 3
        row = {}
        for key in model.inputs:
            if key.startswith('CLOSED_'):
                value = index % 3 == 0
            elif key.startswith('KLINE_'):
                value = close + (1.5 if key.endswith('HIGHPRICE') else -1.5 if key.endswith('LOWPRICE') else 0)
            elif 'NB' in key:
                value = close + (int(key[-1]) - 4.5) * 2
            elif key.endswith('LSTYPE'):
                value = 1 if index % 12 < 6 else -1
            elif key.endswith('LSPRICE') or key.endswith('_EMA') or key.endswith('_PSAR'):
                value = 100.
            elif key.endswith('_DCC'):
                value = float(index % 9)
            else:
                value = math.sin(index * .41) * 1.7
            row[key] = value
        # Exercise missing signals without converting arbitrary NaN into valid
        # input. CUDA NaN is the transport representation of Python None.
        if index in (0, 1, 17, 44):
            for key in model.inputs:
                if not key.startswith(('CLOSED_', 'KLINE_')):
                    row[key] = None
        result.append(row)
    return result


class TEFRegistrationTests(unittest.TestCase):
    def test_installed_models_preserve_descriptors_features_and_private_boundaries(self):
        registry = load_registry(_PROJECT)
        for name in TEF_NAMES:
            path = _ROOT / ('teff_' + name + '.py')
            if not path.is_file():
                continue
            with self.subTest(strategy=name):
                cpu, spec = _load(name), registry.resolve(name)
                self.assertEqual(spec.tef_function_type, name)
                self.assertEqual(spec.parameter_names, tuple(entry['name'] for entry in cpu.DESCRIPTOR))
                strategy = spec.build(_PROJECT)
                self.assertEqual(strategy.contract, 'target')
                self.assertTrue(strategy.independent_targets)
                half_source = require_strategy_precision(strategy, 16)
                self.assertIn('theta_half(', half_source)
                self.assertNotIn(',1.0f)', half_source)
                for feature in spec.features:
                    self.assertEqual(feature, _feature(feature.name))
                    if feature.source == 'indicator':
                        self.assertFalse(feature.closed)

    def test_installed_indicator_bindings_use_exact_cpu_codes_and_gpu_fields(self):
        from research.core.simulation.gpu.strategy_registry import bind_analysis_features
        from research.core.simulation.gpu.plugins import plugins
        for name in TEF_NAMES:
            if not (_ROOT / ('teff_' + name + '.py')).is_file():
                continue
            spec = load_registry(_PROJECT).resolve(name)
            configuration = {}
            for feature in spec.features:
                if feature.source == 'indicator':
                    configuration.setdefault(feature.interval, {})[dict(feature.parameters)['analysisCode']] = {'sentinel': feature.interval}
            with self.subTest(strategy=name):
                bound = bind_analysis_features(spec.features, configuration)
                self.assertEqual(len(bound), len(spec.features))
                for original, feature in zip(spec.features, bound):
                    if feature.source == 'indicator':
                        self.assertIn(feature.field, plugins()[feature.analysis].FIELDS)
                        self.assertEqual(dict(feature.parameters), {'sentinel':feature.interval})
                        self.assertEqual(feature.name, original.name)

    def test_installed_tracker_decoder_reaches_reports_and_saved_result_envelope(self):
        import io
        from research.core.simulation.gpu.reports import _tracker
        from research.core.simulation.results.result_store import writeResult, readResult
        registry = load_registry(_PROJECT)
        for name in TEF_NAMES:
            if not (_ROOT / ('teff_' + name + '.py')).is_file():
                continue
            with self.subTest(strategy=name):
                cpu = _load(name)
                model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
                original = {}
                cpu.getTEF(tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR), _rows(model)[2], original)
                values = [0.] * (len(model.state) + 1)
                values[-1] = 1 if original else 0
                for key, index in model.state.items():
                    value = original.get(key)
                    values[index] = float('nan') if value is None else (
                        1. if value == 'LONG' else -1. if value == 'SHORT' else float(value))
                event = [0.] * 17
                event[1] = 1
                tracker = _tracker(event, values, None, (60, 120),
                                   {'strategyType':'tef', 'teff_functionType':name})
                self.assertEqual(tracker['teff_model'], original)
                stream = io.BytesIO()
                writeResult(stream, 'tef_tracker_offline', {'tradeLogs':[{'tradeControlTracker':tracker}]})
                stream.seek(0)
                saved = readResult(stream)['result']['tradeLogs'][0]['tradeControlTracker']
                self.assertEqual(saved['teff_model'], original)

    def test_unsupported_scalar_constructs_fail_explicitly(self):
        # No temporary module/file is required to exercise fail-closed lowering.
        import ast
        model = ScalarTEF(_ROOT / 'teff_MMACDDEFAULT.py')
        for source in ('[x for x in values]', 'unknown(1)', 'values[index]'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                model.expression(ast.parse(source, mode='eval').body)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
class TEFCUDAParityTests(unittest.TestCase):
    def _installed(self):
        return [name for name in TEF_NAMES if (_ROOT / ('teff_' + name + '.py')).is_file()]

    def _callback(self, model, rows, parameters, bits):
        dtype = torch.float64 if bits == 64 else torch.float32
        analysis = torch.tensor([[float('nan') if row[key] is None else float(row[key]) for key in model.inputs]
                                 for row in rows], dtype=dtype, device='cuda')
        params = torch.tensor(parameters, dtype=dtype, device='cuda')
        output = torch.empty((len(rows), 2 + len(model.state) + 1), dtype=dtype, device='cuda')
        source = ('typedef ' + ('double' if bits == 64 else 'float') + ' real;\n#define THETA_NAN ((real)(0.0/0.0))\n'
                  + strategy_precision_source(bits) + model.cuda(bits == 16) + '''
extern "C" __global__ void drive_tef(const real* analysis,const real* parameters,real* output,int bars){
 real state[TEF_STATE_SIZE]={};
 for(int t=0;t<bars;t++){
  real direction=0,target=0;
  strategy_step(analysis,analysis,parameters,state,0,t,bars,TEF_FEATURES,&direction,&target);
  real* row=output+(long long)t*(TEF_STATE_SIZE+2);
  row[0]=direction;row[1]=target;
  for(int k=0;k<TEF_STATE_SIZE;k++)row[k+2]=state[k];
 }
}
'''.replace('TEF_STATE_SIZE', str(len(model.state) + 1)).replace('TEF_FEATURES', str(len(model.inputs))))
        compile_kernel(source, 'drive_tef', device=analysis.device)(1, 1, (analysis, params, output, ctypes.c_int(len(rows))))
        return output.cpu().tolist()

    def test_all_installed_fp64_decisions_and_trackers_match_original_cpu(self):
        for name in self._installed():
            with self.subTest(strategy=name):
                cpu = _load(name)
                model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
                rows = _rows(model)
                params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
                actual = self._callback(model, rows, params, 64)
                state = {}
                for index, (row, output) in enumerate(zip(rows, actual)):
                    direction, target = cpu.getTEF(params, row, state)
                    expected_direction = 0 if direction is None else 1 if direction == 'LONG' else -1
                    self.assertEqual(output[0], expected_direction, (name, index))
                    self.assertAlmostEqual(output[1], target, places=12, msg=(name, index))
                    decoded = model.decode(output[2:], None, index)['teff_model']
                    self.assertEqual(set(decoded), set(state), (name, index))
                    for key, expected in state.items():
                        if isinstance(expected, (bool, str)) or expected is None:
                            self.assertEqual(decoded[key], expected, (name, index, key))
                        else:
                            self.assertAlmostEqual(decoded[key], expected, places=11, msg=(name, index, key))

    def test_all_installed_fp16_fp32_callbacks_execute_without_price_overflow(self):
        for name in self._installed():
            cpu = _load(name)
            model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
            params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
            rows = _rows(model)
            for bits in (16, 32):
                with self.subTest(strategy=name, precision=bits):
                    actual = self._callback(model, rows, params, bits)
                    for index, output in enumerate(actual):
                        self.assertTrue(math.isfinite(output[1]), (name, bits, index))
                        self.assertLessEqual(abs(output[1]), 1.001)

    def test_registered_models_share_market_limit_adaptive_and_partial_execution(self):
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.strategies import target_strategy
        registry = load_registry(_PROJECT)
        for name in self._installed():
            cpu = _load(name)
            model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
            # Complete bars only here; missing-input/initialization semantics are
            # checked in the direct callback test above.
            rows = _rows(model)[2:]
            for row in rows:
                for key in model.inputs:
                    if row[key] is None:
                        row[key] = 100. if key.endswith(('LSPRICE', '_EMA', '_PSAR')) or 'NB' in key else 0.
            params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
            state, targets = {}, []
            for row in rows:
                direction, value = cpu.getTEF(params, row, state)
                targets.append([0 if direction is None else 1 if direction == 'LONG' else -1, abs(value)])
            analysis = torch.tensor([[[float(value) for value in row.values()] for row in rows]], dtype=torch.float64, device='cuda')
            prices = torch.tensor([[[100., 104., 96., 100.]] * len(rows)], dtype=torch.float64, device='cuda')
            target = torch.tensor([targets], dtype=torch.float64, device='cuda')
            strategy = registry.resolve(name).build(_PROJECT)
            volumes = torch.tensor([[[10000., 5000., 0.]] * len(rows)], dtype=torch.float64, device='cuda')
            for order_type in ('MARKET', 'LIMIT', 'ADAPTIVE'):
                for partial in (False, True):
                    with self.subTest(strategy=name, order=order_type, partial=partial):
                        config = [SymbolConfig(leverage=1, order_type=order_type, order_offset=0)]
                        options = {'precision':64, 'partial_limit_fills':partial,
                                   'liquidity':volumes if partial else None}
                        actual = GPUSimulator().evaluate(prices, analysis, torch.tensor([params], dtype=torch.float64, device='cuda'),
                                                         config, strategy=strategy, **options)
                        expected = GPUSimulator().evaluate(prices, target, torch.ones((1,1), dtype=torch.float64, device='cuda'),
                                                           config, strategy=target_strategy(), **options)
                        torch.testing.assert_close(actual.stats, expected.stats, rtol=0, atol=1e-10)
