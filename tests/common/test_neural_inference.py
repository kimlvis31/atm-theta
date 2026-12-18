"""Real-file inference round trips, corruption rejection and device parity."""
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory
import unittest
import importlib
from copy import deepcopy
from unittest.mock import patch

import torch

from common.neural_networks.inference import createInferenceModel, createModel
from common.neural_networks.model_store import loadInferenceData, saveInferenceModel
from common.neural_networks.model_registry import getInferenceModel
from common.neural_networks.features import buildInputTensor, evaluateNNA, validateInputs
from common.market_analysis.configuration import decodeConfiguration


class NeuralInferenceTests(unittest.TestCase):
    def test_combined_configuration_getter_isolates_nested_settings(self):
        for moduleName in ('live', 'research'):
            with self.subTest(program = moduleName):
                module = importlib.import_module(moduleName + '.core.market_analysis.currency_analysis_configurations')
                configuration = {0: {'SMA_Master': False}, 'combined': {
                    'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                                'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 2}],
                                'params': {'weights': [1, 2]}}}}
                before = deepcopy(configuration)
                worker = module.CurrencyAnalysisConfigurations.__new__(module.CurrencyAnalysisConfigurations)
                worker._CurrencyAnalysisConfigurations__configurations = {'MIXED': configuration}
                result = worker.getConfiguration('MIXED')
                result[0]['SMA_Master'] = True
                result['combined']['TREND_0']['dependencies'][0]['referenceLength'] = 99
                result['combined']['TREND_0']['params']['weights'][0] = 99
                self.assertEqual(configuration, before)
                self.assertEqual(worker.getConfiguration('MIXED'), before)

    def test_feature_windows_normalization_missing_and_future(self):
        def row(value):
            values = [0] * 13
            values[5] = value
            return values
        raw = {'kline': {240: row(999), 300: row(2), 360: row(4), 420: row(999)}}
        aggregated = {1: {'kline': {0: row(999), 180: row(-2), 360: row(4), 540: row(999)},
                          'SMA_0': {180: {'SMA': 4}, 360: {'SMA': 8}, 540: {'SMA': 999}}}}
        combined = {'TREND_0': {360.1: {'VALUE': 5}, 360.2: {'VALUE': 9}}}
        specs = [{'source': 'raw', 'target': 'kline', 'field': 'closeprice', 'normalization': 'minmax'},
                 {'source': 'aggregated', 'target': 'kline', 'field': 'CLOSEPRICE', 'intervalID': 1, 'normalization': 'maxabs'},
                 {'source': 'analysis', 'target': 'SMA_0', 'field': 'SMA', 'intervalID': 1, 'normalization': 'zscore'},
                 {'source': 'combined', 'target': 'TREND_0', 'field': 'VALUE', 'normalization': 'none'}]
        before = deepcopy((raw, aggregated, combined, specs))
        values = buildInputTensor(specs, 2, 360, raw, aggregated, combined)
        torch.testing.assert_close(values, torch.tensor([[0, -.5, -1, 5], [1, 1, 1, 9]], dtype = torch.float32))
        self.assertEqual((raw, aggregated, combined, specs), before)
        for normalization in ('minmax', 'zscore', 'maxabs'):
            constant = {'kline': {300: row(0), 360: row(0)}}
            result = buildInputTensor([dict(specs[0], normalization = normalization)], 2, 360, constant, {})
            torch.testing.assert_close(result, torch.zeros(2, 1))
        for bad in (None, '', float('nan'), float('inf')):
            missing = deepcopy(raw)
            missing['kline'][360][5] = bad
            self.assertIsNone(buildInputTensor([specs[0]], 2, 360, missing, {}))
        missing = deepcopy(raw)
        del missing['kline'][300]
        self.assertIsNone(buildInputTensor([specs[0]], 2, 360, missing, {}))

    def test_interval_nna_to_combined_analysis_to_combined_nna(self):
        from common.market_analysis.analysis_order import CombinedAnalysis
        nna = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
        intervalMetadata = dict(self.metadata(), formatVersion = 2, analysisScope = 'interval', nKlines = 1,
                                inputs = [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}])
        intervalModel = createInferenceModel(dict(intervalMetadata, stateDict = createModel(intervalMetadata).state_dict()))
        row = [0] * 13
        row[5] = 2
        raw = {'kline': {360: row}}
        intervalResults = {}
        nna.generate(0, 360, raw['kline'], {'INTERVAL': intervalModel}, 'INTERVAL', .5, 2, intervalResults,
                     rawTimestamp = 360, dataRaw = raw, dataAggregated = {})
        self.assertIsInstance(intervalResults[360]['NNA'], float)
        aggregated = {0: {'NNA_0': intervalResults}}
        combinedMetadata = dict(self.metadata(), formatVersion = 2, analysisScope = 'combined', minInterval = 0, nKlines = 1,
                                inputs = [{'source': 'combined', 'target': 'TREND_0', 'field': 'VALUE', 'normalization': 'none'},
                                          {'source': 'analysis', 'target': 'NNA_0', 'field': 'NNA', 'intervalID': 0, 'normalization': 'none'}])
        combinedModel = createInferenceModel(dict(combinedMetadata, stateDict = createModel(combinedMetadata).state_dict()))
        configuration = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 0,
                                     'dependencies': [{'source': 'analysis', 'target': 'NNA_0', 'intervalID': 0, 'referenceLength': 1}]},
                         'NNA_1': {'analysisType': 'NNA', 'nnCode': 'COMBINED'}}
        def trend(**data):
            return {'VALUE': data['dataAggregated'][0]['NNA_0'][360]['NNA'] * 2}
        engine = CombinedAnalysis(configuration, {0: {'NNA_0': {'nnCode': 'INTERVAL'}}},
                                  {'INTERVAL': intervalModel, 'COMBINED': combinedModel}, {'TREND': {'FN_GENERATE': trend}})
        output = engine.update(360, 360.25, raw, aggregated)
        self.assertEqual(output['combined_TREND_0_VALUE'], intervalResults[360]['NNA'] * 2)
        self.assertIsInstance(output['combined_NNA_1_NNA'], float)
        self.assertEqual(output['combined_NNA_1_NNA'], evaluateNNA(combinedModel, 360, {}, aggregated, engine.results, .5, 2))
        self.assertFalse(engine.errors)

    def test_configuration_roundtrip_and_basic_rejection(self):
        import json
        configuration = {0: {}, 'combined': {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                           'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 2}]},
                         'NNA_0': {'analysisType': 'NNA', 'nnCode': 'MODEL'}}}
        self.assertEqual(decodeConfiguration(json.loads(json.dumps(configuration))), configuration)
        for bad in ({'combined': configuration['combined']}, {True: {}}, {'0': {}, 0: {}},
                    {0: {}, 'combined': {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5, 'dependencies': []}}}):
            with self.assertRaises(ValueError):
                decodeConfiguration(bad)

    def inputs(self):
        return [{'source': 'raw', 'target': 'kline', 'field': 'closePrice', 'normalization': 'none'},
                {'source': 'aggregated', 'target': 'depth', 'field': 'BIDS0', 'intervalID': 1, 'normalization': 'maxabs'},
                {'source': 'analysis', 'target': 'SMA_0', 'field': 'VALUE', 'intervalID': 1, 'normalization': 'zscore'}]

    def test_v2_real_file_models(self):
        with TemporaryDirectory(prefix = 'neural_inference_', dir = Path(__file__).parent) as directory:
            for networkType, scope in product(('MLP', 'CNN', 'RNN'), ('interval', 'combined')):
                with self.subTest(networkType = networkType, scope = scope):
                    metadata = dict(self.metadata(networkType), formatVersion = 2, inputs = self.inputs(), analysisScope = scope)
                    model = createModel(metadata)
                    self.assertEqual(model.getInputs(), metadata['inputs'])
                    self.assertEqual(model.getAnalysisScope(), scope)
                    copied = model.getInputs()
                    copied[0]['field'] = 'OPENPRICE'
                    self.assertEqual(model.getInputs(), metadata['inputs'])
                    samples = torch.linspace(-1, 1, 30).reshape(2, 5, 3)
                    model.eval()
                    with torch.inference_mode():
                        expected = model(samples)
                    saveInferenceModel(directory, networkType, metadata, model)
                    loaded = loadInferenceData(directory, networkType)
                    inference = createInferenceModel(loaded)
                    self.assertEqual(loaded['analysisScope'], scope)
                    self.assertEqual(inference.getAnalysisScope(), scope)
                    self.assertEqual(inference.getInputs(), metadata['inputs'])
                    inference.getInputs()[0]['field'] = 'OPENPRICE'
                    self.assertEqual(inference.getInputs(), metadata['inputs'])
                    torch.testing.assert_close(inference.forward(samples), expected)
                    torch.testing.assert_close(inference.forward(samples[0]), expected[0])
                    torch.testing.assert_close(inference.forward(samples[0].flatten()), expected[0])
                    with self.assertRaises(ValueError):
                        inference.forward(torch.zeros(5, 6))
                    if torch.cuda.is_available():
                        gpu = createInferenceModel(loaded, device = 'cuda')
                        torch.testing.assert_close(gpu.forward(samples).cpu(), expected, rtol = 1e-4, atol = 1e-5)
            self.assertIsNone(createModel(self.metadata()).getInputs())
            self.assertIsNone(createInferenceModel(self.modelData()).getInputs())
            self.assertEqual(createModel(self.metadata()).getAnalysisScope(), 'interval')
            self.assertEqual(createInferenceModel(self.modelData()).getAnalysisScope(), 'interval')

    def test_v2_analysis_scope_required(self):
        for scope in (None, '', 'Interval', 'global', True, 0):
            metadata = dict(self.metadata(), formatVersion = 2, inputs = self.inputs(), analysisScope = scope)
            with self.subTest(scope = scope), self.assertRaises(ValueError):
                createModel(metadata)
            with self.subTest(inferenceScope = scope), self.assertRaises(ValueError):
                createInferenceModel(dict(metadata, stateDict = {}))
        metadata = dict(self.metadata(), formatVersion = 2, inputs = self.inputs())
        with self.assertRaises(ValueError):
            createModel(metadata)
        self.assertEqual(createModel(dict(metadata, analysisScope = 'combined')).getMinInterval(), 0)
        self.assertIsNone(createModel(dict(metadata, analysisScope = 'interval')).getMinInterval())
        with self.assertRaisesRegex(ValueError, 'only supported for combined'):
            createModel(dict(metadata, analysisScope = 'interval', minInterval = 0))

    def test_scope_reference_restrictions(self):
        specs = self.inputs()
        specs[2]['intervalID'] = 2
        with self.assertRaises(ValueError):
            createModel(dict(self.metadata(), formatVersion = 2, analysisScope = 'interval', inputs = specs))
        createModel(dict(self.metadata(), formatVersion = 2, analysisScope = 'combined', inputs = specs))
        specs = [dict(self.inputs()[2], target = 'NNA_0', field = 'NNA')]
        with self.assertRaises(ValueError):
            validateInputs(specs, 'interval')
        validateInputs(specs, 'combined')
        specs = [{'source': 'combined', 'target': 'TREND_0', 'field': 'VALUE', 'normalization': 'none'}]
        validateInputs(specs, 'combined')
        with self.assertRaises(ValueError):
            validateInputs(specs, 'interval')
        with self.assertRaises(ValueError):
            validateInputs([dict(specs[0], target = 'NNA_0')], 'combined')

    def test_v2_invalid_inputs(self):
        for key, value in (('source', 'unknown'), ('target', 'NNA_0'), ('target', 'SMA_bad'),
                           ('intervalID', True), ('intervalID', '1'), ('intervalID', 15),
                           ('normalization', 'unknown'), ('field', '')):
            specs = self.inputs()
            specs[2][key] = value
            with self.subTest(key = key, value = value), self.assertRaises(ValueError):
                createModel(dict(self.metadata(), formatVersion = 2, inputs = specs, analysisScope = 'interval'))
        for specs in (None, [], {}, [dict(self.inputs()[0], field = 'NOT_A_FIELD')],
                      [dict(self.inputs()[0], intervalID = 1)], [dict(self.inputs()[0], extra = 1)]):
            with self.subTest(specs = specs), self.assertRaises(ValueError):
                validateInputs(specs)
        specs = self.inputs()
        del specs[1]['intervalID']
        with self.assertRaises(ValueError):
            validateInputs(specs)
        validateInputs([dict(self.inputs()[2], target = 'MMACD')])
        for target in ('NNA', 'nna_1'):
            with self.assertRaises(ValueError):
                validateInputs([dict(self.inputs()[2], target = target)])

    def metadata(self, networkType = 'MLP', device = 'cpu'):
        return {'formatVersion': 1, 'neuralNetworkType': networkType,
                'nKlines': 5, 'hiddenSize': 7, 'device': device}

    def modelData(self, networkType = 'MLP', device = 'cpu'):
        metadata = self.metadata(networkType, device)
        return dict(metadata, stateDict = createModel(metadata).state_dict())

    def test_real_file_roundtrip_and_device_parity(self):
        available = torch.cuda.is_available()
        print('\nInference CUDA available:', available)
        if available:
            print('Inference GPU:', torch.cuda.get_device_name(0))
        else:
            print('Inference GPU: unavailable; CPU checks remain active')
        with TemporaryDirectory(prefix = 'neural_inference_', dir = Path(__file__).parent) as directory:
            for networkType in ('MLP', 'CNN', 'RNN'):
                with self.subTest(networkType = networkType):
                    metadata = self.metadata(networkType)
                    model = createModel(metadata)
                    model.eval()
                    inputs = torch.linspace(-1, 1, 60).reshape(2, 5, 6)
                    with torch.inference_mode():
                        expected = model(inputs)
                    saveInferenceModel(directory, networkType, metadata, model)
                    self.assertTrue(list(Path(directory).rglob('*.safetensors')))
                    loaded = loadInferenceData(directory, networkType)
                    inference = createInferenceModel(loaded)
                    print(networkType, 'execution device:', inference.getDevice())
                    self.assertNotIn('analysisScope', loaded)
                    self.assertEqual(inference.getAnalysisScope(), 'interval')
                    self.assertEqual(inference.getNKlines(), 5)
                    self.assertEqual(inference.getDevice(), 'cpu')
                    output = inference.forward(inputData = inputs)
                    self.assertEqual(tuple(output.shape), (2, 1))
                    self.assertFalse(output.requires_grad)
                    torch.testing.assert_close(output, expected)
                    for sample in (inputs[0], inputs[0].flatten(), inputs[0].tolist()):
                        single = inference.forward(inputData = sample)
                        self.assertEqual(tuple(single.shape), (1,))
                        torch.testing.assert_close(single, expected[0])
                    self.assertTrue(bool(((output >= 0) & (output <= 1)).all()))
                    auto = createInferenceModel(loaded, device = 'auto')
                    self.assertEqual(auto.getDevice(), 'cuda' if available else 'cpu')
                    torch.testing.assert_close(auto.forward(inputs).cpu(), expected, rtol = 1e-4, atol = 1e-5)
                    if available:
                        for device in ('cuda', 'cuda:0'):
                            gpu = createInferenceModel(loaded, device = device)
                            print(networkType, 'execution device:', gpu.getDevice())
                            for sample, target in ((inputs, expected), (inputs[0], expected[0]), (inputs[0].flatten(), expected[0])):
                                torch.testing.assert_close(gpu.forward(sample).cpu(), target, rtol = 1e-4, atol = 1e-5)
                                torch.testing.assert_close(gpu.forward(sample.cuda()).cpu(), target, rtol = 1e-4, atol = 1e-5)

    def test_device_selection(self):
        data = self.modelData()
        with patch('common.neural_networks.inference.torch.cuda.is_available', return_value = False):
            self.assertEqual(createInferenceModel(data, device = 'auto').getDevice(), 'cpu')
            for device in ('cuda', 'cuda:0'):
                with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                    createInferenceModel(data, device = device)
        for device in ('gpu', 'cuda:1', '', 0):
            with self.subTest(device = device), self.assertRaises(ValueError):
                createInferenceModel(data, device = device)
        for device in ('cpu', 'auto'):
            metadata = self.metadata(device = device)
            self.assertEqual(next(createModel(metadata).parameters()).device.type, 'cpu')

    def test_invalid_metadata_and_preallocation_rejection(self):
        for key, value in (('formatVersion', 2), ('formatVersion', True), ('neuralNetworkType', 'LSTM'),
                           ('nKlines', 0), ('nKlines', True), ('hiddenSize', -1), ('hiddenSize', 1.5), ('device', 'gpu')):
            data = self.modelData()
            data[key] = value
            with self.subTest(key = key, value = value), self.assertRaises(ValueError):
                createInferenceModel(data)
        for key in ('formatVersion', 'nKlines', 'hiddenSize', 'neuralNetworkType'):
            data = self.modelData()
            del data[key]
            with self.subTest(missing = key), self.assertRaises(ValueError):
                createInferenceModel(data)
        for networkType in ('MLP', 'CNN', 'RNN'):
            for key in ('hiddenSize', 'nKlines'):
                data = self.modelData(networkType)
                data[key] = 10 ** 15
                # CNN/RNN weights do not depend on sequence length; huge lengths
                # do not allocate any model parameters and are not rejected here.
                if key == 'nKlines' and networkType != 'MLP':
                    continue
                with patch('common.neural_networks.inference.createModel') as constructor:
                    with self.assertRaises(ValueError):
                        createInferenceModel(data)
                    constructor.assert_not_called()

    def test_invalid_input(self):
        inference = createInferenceModel(self.modelData())
        for inputs in (torch.zeros(29), torch.zeros(4, 6), torch.zeros(1, 5, 5),
                       torch.zeros(0, 5, 6), torch.tensor(1.), torch.full((5, 6), float('nan')),
                       torch.full((5, 6), float('inf'))):
            with self.subTest(shape = tuple(inputs.shape)), self.assertRaises(ValueError):
                inference.forward(inputs)

    def test_incomplete_or_invalid_weights(self):
        for corruption in ('missing', 'extra', 'shape', 'dtype', 'nan', 'inf', 'absent'):
            data = self.modelData()
            state = data['stateDict']
            if corruption == 'missing':
                del state['output.bias']
            elif corruption == 'extra':
                state['extra'] = torch.zeros(1)
            elif corruption == 'shape':
                state['output.bias'] = torch.zeros(2)
            elif corruption == 'dtype':
                state['output.bias'] = state['output.bias'].double()
            elif corruption in ('nan', 'inf'):
                state['output.bias'].fill_(float(corruption))
            else:
                del data['stateDict']
            with self.subTest(corruption = corruption), self.assertRaises(ValueError):
                createInferenceModel(data)

    def test_truncated_file_is_rejected(self):
        with TemporaryDirectory(prefix = 'neural_inference_', dir = Path(__file__).parent) as directory:
            metadata = self.metadata()
            saveInferenceModel(directory, 'truncated', metadata, createModel(metadata))
            path = next(Path(directory).rglob('*.safetensors'))
            contents = path.read_bytes()
            path.write_bytes(contents[:len(contents) // 2])
            with self.assertRaises(Exception):
                loadInferenceData(directory, 'truncated')

    def test_registry_reuses_and_refreshes_changed_file(self):
        with TemporaryDirectory(prefix = 'neural_inference_', dir = Path(__file__).parent) as directory:
            metadata = self.metadata()
            model = createModel(metadata)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            saveInferenceModel(directory, 'cached', metadata, model)
            data = loadInferenceData(directory, 'cached')
            first = getInferenceModel(directory, 'cached', data)
            self.assertIs(first, getInferenceModel(directory, 'cached', loadInferenceData(directory, 'cached')))
            inputs = torch.zeros(5, 6)
            torch.testing.assert_close(first.forward(inputs), torch.tensor([0.5]))
            with torch.no_grad():
                model.output.bias.fill_(2.)
            saveInferenceModel(directory, 'cached', metadata, model)
            changed = getInferenceModel(directory, 'cached', loadInferenceData(directory, 'cached'))
            self.assertIsNot(first, changed)
            torch.testing.assert_close(changed.forward(inputs), torch.sigmoid(torch.tensor([2.])))
            torch.testing.assert_close(first.forward(inputs), torch.tensor([0.5]))
