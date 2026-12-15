"""Real-file inference round trips, corruption rejection and device parity."""
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from common.neural_networks.inference import createInferenceModel, createModel
from common.neural_networks.model_store import loadInferenceData, saveInferenceModel
from common.neural_networks.model_registry import getInferenceModel
from common.neural_networks.features import validateInputs


class NeuralInferenceTests(unittest.TestCase):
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
