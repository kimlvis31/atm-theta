"""Ordinary module parameters do not require a central validator branch."""
from types import SimpleNamespace
import unittest
from unittest import mock
from pathlib import Path

from research.core.simulation.gpu.analysis import AnalysisCache


class ModuleParameterPackingTests(unittest.TestCase):
    def test_standalone_parallel_module_requires_no_source_file_or_central_dispatch(self):
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        plugin = SimpleNamespace(PATH = Path('unused'), build_parallel_source = mock.Mock(),
            PARALLEL = {'scratch': lambda parameters: parameters[0],
                        'stages': ('custom_stage',), 'launches': lambda total, count: ((count, 32),)})
        with mock.patch('research.core.simulation.gpu.parallel_analysis.get_plugin', return_value = plugin):
            kernel = ParallelIndicatorKernel('CUSTOM', 64, 'cuda', mock.Mock(), (2,))
        self.assertTrue(kernel.parallel_available)
        self.assertIsNone(kernel.path)
        self.assertEqual(kernel.workspace_bytes(200, 200), 200 * 2 * 8)
        plugin.build_parallel_source.assert_not_called()

    def test_module_callback_packs_custom_parameters_before_legacy_validator(self):
        cache = object.__new__(AnalysisCache)
        cache.precisions = {'price': 5, 'quantity': 4, 'quote': 5}
        parameters = {'analysisCode': 'CUSTOM_0', 'lineIndex': 0, 'custom_period': 17}
        pack = mock.Mock(return_value = ((('custom_period', 17),), [17, 5]))
        plugin = SimpleNamespace(pack_parameters = pack)
        with mock.patch('research.core.simulation.gpu.analysis.plugins', return_value = {'CUSTOM': plugin}):
            key, packed = cache._parameters('CUSTOM', parameters)
        self.assertEqual(key, (('custom_period', 17),))
        self.assertEqual(packed, [17, 5])
        pack.assert_called_once_with({'custom_period': 17}, cache.precisions)
        self.assertEqual(parameters['analysisCode'], 'CUSTOM_0')

    def test_existing_module_without_callback_retains_parameter_validation(self):
        cache = object.__new__(AnalysisCache)
        cache.precisions = {'price': 5, 'quantity': 4, 'quote': 5}
        key, packed = cache._parameters('SMA', {'nSamples': 17})
        self.assertEqual(key, (('nSamples', 17),))
        self.assertEqual(packed, [17, 0, 5, 4, 5, 0.])
        with self.assertRaises(ValueError):
            cache._parameters('SMA', {'nSamples': 1})
