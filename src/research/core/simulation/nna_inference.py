"""Research simulation inference with explicit device and FP64 accumulation.

Stored weights and normalized input values retain their original FP32 contract.
FP64 simulation evaluates the network in double and returns a FP32 prediction;
this deliberately differs from the earlier CPU FP32 inference baseline. Live,
training and optimization continue to use their existing inference factories.
"""
from collections.abc import Mapping

import torch

from common.neural_networks.inference import (
    _InferenceModel, _Model, _validateMetadata, validateModelState)


class ResearchInferenceModel(_InferenceModel):
    def __init__(self, model, nKlines, device, precision):
        super().__init__(model, nKlines, device)
        self.inference_precision = precision
        self.inference_dtype = torch.float64 if precision == 64 else torch.float32
        self._research_input_size = model.inputSize
        hidden_rows = 1 if model.neuralNetworkType == 'MLP' else nKlines
        self.inference_workspace_bytes_per_row = ((nKlines * model.inputSize +
            (2 * hidden_rows + 1) * model.output.in_features + 2) * 8 if precision == 64 else 0)
        if precision == 64 and torch.device(device).type == 'cuda':
            # Conv's channel transpose/materialization and three-wide input
            # columns coexist with its activation. Recurrent inference also
            # retains projected inputs, sequence output and backend work rows.
            # These are scheduling bounds; model arithmetic remains unchanged.
            if model.neuralNetworkType == 'CNN':
                self.inference_workspace_bytes_per_row += 4 * nKlines * model.inputSize * 8
            elif model.neuralNetworkType == 'RNN':
                self.inference_workspace_bytes_per_row += (2 * nKlines + 3) * model.output.in_features * 8

    def forward(self, inputData):
        # Quantize once at the established FP32 input boundary. Promoting those
        # exact values changes network accumulation, never feature normalization.
        value = (inputData.detach().to(dtype=torch.float32) if isinstance(inputData, torch.Tensor)
                 else torch.as_tensor(inputData, dtype=torch.float32, device='cpu'))
        single = value.ndim in (1, 2)
        window = self.getNKlines()
        fields = self._research_input_size
        if value.ndim == 1 and value.numel() == window * fields:
            value = value.reshape(1, window, fields)
        elif value.ndim == 2 and tuple(value.shape) == (window, fields):
            value = value.unsqueeze(0)
        elif value.ndim != 3 or tuple(value.shape[1:]) != (window, fields):
            raise ValueError('Input must have shape [inputSize*nKlines], [nKlines,inputSize] or [batch,nKlines,inputSize]')
        if value.shape[0] < 1 or not bool(torch.isfinite(value).all()):
            raise ValueError('Input must contain a nonempty batch of finite values')
        value = value.to(device=self.getDevice(), dtype=self.inference_dtype)
        with torch.inference_mode():
            output = self._InferenceModel__model(value).to(dtype=torch.float32)
        return output[0] if single else output


def create_research_inference_model(modelData, *, device, precision=64):
    """Create one simulation-owned model; no shared/global model cache is used."""
    if not isinstance(modelData, Mapping):
        raise ValueError('Model data must be a mapping')
    _validateMetadata(modelData)
    validateModelState(modelData, modelData.get('stateDict'))
    if type(precision) is not int or precision not in (16, 32, 64):
        raise ValueError('Research inference precision must be 16, 32 or 64')
    selected = torch.device(device)
    if selected.type not in ('cpu', 'cuda') or selected.type == 'cpu' and selected.index is not None:
        raise ValueError('Research inference device must explicitly be cpu or cuda')
    if selected.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Research CUDA inference requires an available CUDA device')
    dtype = torch.float64 if precision == 64 else torch.float32
    required = sum(value.numel() for value in modelData['stateDict'].values()) * (8 if precision == 64 else 4)
    if selected.type == 'cuda' and required >= int(torch.cuda.mem_get_info(selected)[0] * .7):
        raise MemoryError('Research NNA weights exceed current available CUDA-memory budget')
    model = _Model(modelData, device=selected, dtype=dtype)
    model.load_state_dict(modelData['stateDict'], strict=True)
    model.eval()
    result = ResearchInferenceModel(model, modelData['nKlines'], str(selected), precision)
    result.parameter_bytes = required
    return result
