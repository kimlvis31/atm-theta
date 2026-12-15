"""Real-file inference round trips, corruption rejection and device parity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from common.neural_networks.inference import createInferenceModel, createModel
from common.neural_networks.model_store import loadInferenceData, saveInferenceModel
from common.neural_networks.model_registry import getInferenceModel


class NeuralInferenceTests(unittest.TestCase):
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
