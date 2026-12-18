import importlib
import os
import unittest
from pathlib import Path
from unittest import mock

from common.market_analysis import analyzers


ANALYSIS_PACKAGES = {
    'bollinger_band': 'BOL',
    'directional_movement_index_average_directional_index': 'DMIxADX',
    'interpreted_volume_profile': 'IVP',
    'money_flow_index': 'MFI',
    'moving_average_exponential': 'EMA',
    'moving_average_simple': 'SMA',
    'moving_average_weighted': 'WMA',
    'multi_moving_average_convergence_divergence': 'MMACD',
    'net_execution_strength': 'NES',
    'neural_network_analysis': 'NNA',
    'parabolic_stop_and_reverse': 'PSAR',
    'swing': 'SWING',
    'temporal_probability_distribution': 'TPD',
    'volume': 'VOL',
    'weighted_order_imbalance': 'WOI',
}


class AnalysisPackageTests(unittest.TestCase):
    def testPackagedAnalysesRegisterTheirProductionFunctions(self):
        directory = Path(analyzers.analysis_modules_path)
        packages = dict(ANALYSIS_PACKAGES)
        for name, code in (('market_sentiment', 'MST'), ('short_term_scalar', 'STS')):
            if (directory / name / 'analysis.py').is_file():
                packages[name] = code
        discovered = set(analyzers.getAnalysisModuleNames(str(directory)))
        self.assertNotIn('template.analysis', discovered)
        self.assertNotIn('template', discovered)
        for name, code in packages.items():
            with self.subTest(package = name):
                self.assertIn(name + '.analysis', discovered)
                self.assertFalse((directory / (name + '.py')).exists())
                package = importlib.import_module('data.common.market-analysis.' + name)
                module = importlib.import_module('data.common.market-analysis.' + name + '.analysis')
                registered = analyzers.ANALYSES[code]
                self.assertEqual(module.ANALYSIS_CODE, code)
                self.assertIs(package.generate, module.generate)
                self.assertIs(registered['FN_GENERATE'], module.generate)
                self.assertIs(registered['FN_CONSTRUCT_AP'], module.construct_analysis_parameters)
                self.assertIs(registered['FN_LINEARIZE'], module.linearize)
                params, invalid = registered['FN_CONSTRUCT_AP']({code + '_Master': False})
                self.assertEqual(params, {})
                self.assertFalse(invalid)

    def testDiscoveryKeepsLegacyFilesAndPrefersPackages(self):
        directory = os.path.join('analysis', 'plugins')
        entries = ['legacy.py', 'packaged.py', 'packaged', 'template', 'template.py', '__init__.py', '__pycache__', 'notes.txt']
        files = {os.path.join(directory, name) for name in ('legacy.py', 'packaged.py', 'template.py', '__init__.py')}
        files.update(os.path.join(directory, name, 'analysis.py') for name in ('packaged', 'template'))
        directories = {os.path.join(directory, name) for name in ('packaged', 'template', '__pycache__')}
        with mock.patch.object(analyzers.os, 'listdir', return_value = entries), \
             mock.patch.object(analyzers.os.path, 'isdir', side_effect = directories.__contains__), \
             mock.patch.object(analyzers.os.path, 'isfile', side_effect = files.__contains__):
            self.assertEqual(list(analyzers.getAnalysisModuleNames(directory)), ['legacy', 'packaged.analysis'])

    def testRegisteredSMAProducesWarmupIncrementalAndCorrectionResults(self):
        module = importlib.import_module('data.common.market-analysis.moving_average_simple.analysis')
        klines = {timestamp: [0] * module.KLINDEX_CLOSEPRICE + [price]
                  for timestamp, price in ((0, 10.), (60, 20.), (120, 30.), (180, 40.))}
        results = {}
        def generate(timestamp):
            return analyzers.analysisGenerator('SMA', intervalID = 0, precisions = {'price': 3},
                                              timestamp = timestamp, klines = klines,
                                              nSamples = 3, analysisResults = results)
        self.assertEqual(generate(60), (2, 3))
        self.assertIsNone(results[60]['SMA'])
        self.assertTrue(results[60]['fullCompute'])
        self.assertEqual(generate(120), (2, 3))
        self.assertEqual(results[120], {'PRICESUM': 60., 'SMA': 20., 'fullCompute': False})
        self.assertEqual(generate(180), (2, 3))
        self.assertEqual(results[180], {'PRICESUM': 90., 'SMA': 30., 'fullCompute': False})
        klines[180][module.KLINDEX_CLOSEPRICE] = 43.
        generate(180)
        self.assertEqual(results[180], {'PRICESUM': 93., 'SMA': 31., 'fullCompute': False})
        self.assertEqual(module.linearize(0, 'SMA_0', results[180]), {'0_SMA_0_SMA': 31.})
