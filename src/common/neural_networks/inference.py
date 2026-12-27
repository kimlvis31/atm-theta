"""Standard model construction and validated, evaluation-only inference."""
from collections.abc import Mapping
from copy import deepcopy
import math
import time
from common import diagnostics as diagnostics

from .features import validateInputs

import torch


def _diagnosticsEnabled():
    try:
        return diagnostics.enabled()
    except Exception:
        return False


def _diagnostic(name, value = 1, **tags):
    try:
        if diagnostics.enabled():
            diagnostics.observe(name, value, **tags)
    except Exception:
        pass



def _positiveInteger(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def _validateMetadata(metadata):
    if not isinstance(metadata, Mapping):
        raise ValueError('Model metadata must be a mapping')
    if type(metadata.get('formatVersion')) is not int or metadata['formatVersion'] not in (1, 2):
        raise ValueError('Unsupported model formatVersion')
    if metadata['formatVersion'] == 2:
        if metadata.get('analysisScope') not in ('interval', 'combined'):
            raise ValueError('analysisScope must be interval or combined for formatVersion 2')
        validateInputs(metadata.get('inputs'), metadata['analysisScope'])
        if 'minInterval' in metadata:
            if metadata['analysisScope'] != 'combined':
                raise ValueError('minInterval is only supported for combined models')
            _value = metadata['minInterval']
            try:
                _valid = type(_value) in (int, float) and math.isfinite(_value) and _value >= 0
            except OverflowError:
                _valid = False
            if not _valid:
                raise ValueError('minInterval must be finite nonnegative seconds')
    if metadata.get('neuralNetworkType') not in ('MLP', 'CNN', 'RNN'):
        raise ValueError('neuralNetworkType must be MLP, CNN or RNN')
    _positiveInteger(metadata.get('nKlines'), 'nKlines')
    _positiveInteger(metadata.get('hiddenSize'), 'hiddenSize')
    if metadata.get('device', 'auto') not in ('cpu', 'cuda', 'cuda:0', 'auto'):
        raise ValueError('device must be cpu, cuda, cuda:0 or auto')


def _resolveDevice(device):
    if device not in ('cpu', 'cuda', 'cuda:0', 'auto'):
        raise ValueError('device must be cpu, cuda, cuda:0 or auto')
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was explicitly requested, but CUDA is unavailable')
    return device


class _Model(torch.nn.Module):
    def __init__(self, metadata, *, device='cpu', dtype=torch.float32):
        super().__init__()
        self.neuralNetworkType = metadata['neuralNetworkType']
        self.nKlines = metadata['nKlines']
        self.inputs = deepcopy(metadata.get('inputs')) if metadata['formatVersion'] == 2 else None
        self.inputSize = len(self.inputs) if self.inputs is not None else 6
        self.analysisScope = metadata['analysisScope'] if metadata['formatVersion'] == 2 else 'interval'
        self.minInterval = metadata.get('minInterval', 0 if self.analysisScope == 'combined' else None) if metadata['formatVersion'] == 2 else None
        _hiddenSize = metadata['hiddenSize']
        if self.neuralNetworkType == 'MLP':
            self.hidden = torch.nn.Linear(self.nKlines * self.inputSize, _hiddenSize, device = device, dtype = dtype)
        elif self.neuralNetworkType == 'CNN':
            self.hidden = torch.nn.Conv1d(self.inputSize, _hiddenSize, kernel_size = 3, padding = 1, device = device, dtype = dtype)
        else:
            self.hidden = torch.nn.RNN(self.inputSize, _hiddenSize, batch_first = True, device = device, dtype = dtype)
        self.output = torch.nn.Linear(_hiddenSize, 1, device = device, dtype = dtype)

    def getInputs(self):
        return deepcopy(self.inputs)

    def getAnalysisScope(self):
        return self.analysisScope

    def getMinInterval(self):
        return self.minInterval

    def forward(self, inputData):
        if inputData.ndim != 3 or tuple(inputData.shape[1:]) != (self.nKlines, self.inputSize):
            raise ValueError('Model input must have shape [batch, nKlines, inputSize]')
        if self.neuralNetworkType == 'MLP':
            _hidden = torch.relu(self.hidden(inputData.flatten(start_dim = 1)))
        elif self.neuralNetworkType == 'CNN':
            _hidden = torch.relu(self.hidden(inputData.transpose(1, 2))).mean(dim = 2)
        else:
            _sequence, _state = self.hidden(inputData)
            _hidden = _sequence[:, -1, :]
        return torch.sigmoid(self.output(_hidden))


def createModel(metadata):
    """Create a fresh CPU float32 model for initialization or training."""
    _validateMetadata(metadata)
    return _Model(metadata)


def validateModelState(metadata, stateDict):
    """Validate metadata and complete CPU weights without allocating a model."""
    _validateMetadata(metadata)
    if not isinstance(stateDict, Mapping):
        raise ValueError('A complete trained stateDict is required for inference')
    _inputSize = len(metadata['inputs']) if metadata['formatVersion'] == 2 else 6
    _hiddenSize = metadata['hiddenSize']
    _expected = {'output.weight': (1, _hiddenSize), 'output.bias': (1,)}
    if metadata['neuralNetworkType'] == 'MLP':
        _expected.update({'hidden.weight': (_hiddenSize, metadata['nKlines'] * _inputSize), 'hidden.bias': (_hiddenSize,)})
    elif metadata['neuralNetworkType'] == 'CNN':
        _expected.update({'hidden.weight': (_hiddenSize, _inputSize, 3), 'hidden.bias': (_hiddenSize,)})
    else:
        _expected.update({'hidden.weight_ih_l0': (_hiddenSize, _inputSize), 'hidden.weight_hh_l0': (_hiddenSize, _hiddenSize),
                          'hidden.bias_ih_l0': (_hiddenSize,), 'hidden.bias_hh_l0': (_hiddenSize,)})
    if set(stateDict) != set(_expected):
        raise ValueError('stateDict keys do not match the model architecture')
    for _name, _tensor in stateDict.items():
        if not isinstance(_tensor, torch.Tensor) or _tensor.device.type != 'cpu':
            raise ValueError('stateDict tensors must be CPU tensors: ' + _name)
        if _tensor.dtype != torch.float32 or _tensor.layout != torch.strided:
            raise ValueError('stateDict tensors must be dense float32: ' + _name)
        if tuple(_tensor.shape) != _expected[_name]:
            raise ValueError('stateDict tensor shape mismatch: ' + _name)
        if not torch.isfinite(_tensor).all().item():
            raise ValueError('stateDict contains non-finite values: ' + _name)


class _InferenceModel:
    def __init__(self, model, nKlines, device):
        self.__model = model
        self.inputs = model.getInputs()
        self.__analysisScope = model.getAnalysisScope()
        self.__minInterval = model.getMinInterval()
        self.__inputSize = len(self.inputs) if self.inputs is not None else 6
        self.__nKlines = nKlines
        self.__device = device

    def getNKlines(self):
        return self.__nKlines

    def getInputs(self):
        return deepcopy(self.inputs)

    def getDevice(self):
        return self.__device

    def getAnalysisScope(self):
        return self.__analysisScope

    def getMinInterval(self):
        return self.__minInterval

    def forward(self, inputData):
        enabled = _diagnosticsEnabled()
        if not enabled:
            return self.__forwardInput(inputData, False)
        started = time.perf_counter()
        device = 'cuda' if str(self.__device).startswith('cuda') else 'cpu'
        try:
            return self.__forwardInput(inputData, True)
        except Exception as error:
            _diagnostic('inference_errors', stage = 'direct', device = device, reason = type(error).__name__)
            raise
        finally:
            # CUDA is asynchronous: this measures host submission, never forces a sync.
            _diagnostic('inference_forward_host_ms', (time.perf_counter()-started)*1000, stage = 'direct', device = device)

    def __forwardInput(self, inputData, recordDiagnostics):
        if isinstance(inputData, torch.Tensor):
            _input = inputData.detach().to(dtype = torch.float32)
        else:
            _input = torch.as_tensor(inputData, device = 'cpu', dtype = torch.float32)
        _single = _input.ndim in (1, 2)
        if _input.ndim == 1 and _input.numel() == self.__nKlines * self.__inputSize:
            _input = _input.reshape(1, self.__nKlines, self.__inputSize)
        elif _input.ndim == 2 and tuple(_input.shape) == (self.__nKlines, self.__inputSize):
            _input = _input.unsqueeze(0)
        elif _input.ndim != 3 or tuple(_input.shape[1:]) != (self.__nKlines, self.__inputSize):
            raise ValueError('Input must have shape [inputSize*nKlines], [nKlines, inputSize] or [batch, nKlines, inputSize]')
        if _input.shape[0] < 1 or not torch.isfinite(_input).all().item():
            raise ValueError('Input must contain a nonempty batch of finite values')
        _input = _input.to(device = self.__device)
        if recordDiagnostics:
            _diagnostic('inference_batch_size', int(_input.shape[0]), stage = 'direct',
                        device = 'cuda' if str(self.__device).startswith('cuda') else 'cpu')
        with torch.inference_mode():
            _output = self.__model(_input)
        return _output[0] if _single else _output


def createInferenceModel(modelData, device = None):
    """Load complete persisted parameters; never substitute a fresh model."""
    if not isinstance(modelData, Mapping):
        raise ValueError('Model data must be a mapping')
    _validateMetadata(modelData)
    _device = _resolveDevice(device if device is not None else modelData.get('device', 'auto'))
    validateModelState(modelData, modelData.get('stateDict'))
    _model = createModel(modelData)
    _model.load_state_dict(modelData['stateDict'], strict = True)
    _model.to(device = _device)
    _model.eval()
    return _InferenceModel(_model, modelData['nKlines'], _device)
