"""Research-owned FP32/default or explicitly selected native FP16/FP8 inference.

Stored weights and normalized inputs retain the original FP32 boundary. Account
and indicator precision do not choose network precision. Live/training factories
and their numerical implementation are unchanged.
"""
from collections.abc import Mapping

import torch

from common.neural_networks.inference import (
    _InferenceModel, _Model, _validateMetadata, validateModelState)
from .inference_precision import resolve_inference_precision


class ResearchInferenceModel(_InferenceModel):
    def __init__(self, model, nKlines, device, precision):
        super().__init__(model, nKlines, device)
        self.inference_precision = precision
        self._research_inference = True
        self.inference_dtype = (torch.float8_e4m3fn if precision==8 else
                                torch.float16 if precision==16 else torch.float32)
        self._input_compute_dtype = torch.float16 if precision==16 else torch.float32
        self._research_input_size = model.inputSize
        hidden_rows = 1 if model.neuralNetworkType == 'MLP' else nKlines
        item_bytes = 2 if precision == 16 else 4
        self.inference_workspace_bytes_per_row = 0
        self.inference_workspace_fixed_bytes = getattr(model,'inference_workspace_fixed_bytes',0)
        if torch.device(device).type == 'cuda':
            self.inference_workspace_bytes_per_row = (nKlines * model.inputSize +
                (2 * hidden_rows + 1) * model.output.in_features + 2) * item_bytes
            # Conv's channel transpose/materialization and three-wide input
            # columns coexist with its activation. Recurrent inference also
            # retains projected inputs, sequence output and backend work rows.
            # These are scheduling bounds; model arithmetic remains unchanged.
            if model.neuralNetworkType == 'CNN':
                self.inference_workspace_bytes_per_row += 4 * nKlines * model.inputSize * item_bytes
            elif model.neuralNetworkType == 'RNN':
                self.inference_workspace_bytes_per_row += (2 * nKlines + 3) * model.output.in_features * item_bytes

    def forward(self, inputData):
        # Preserve the original FP32 input boundary. Explicit FP16 changes only
        # the selected network's weights/inputs, never the normalization rules.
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
        value = value.to(device=self.getDevice(), dtype=self._input_compute_dtype)
        with torch.inference_mode():
            output = self._InferenceModel__model(value).to(dtype=torch.float32)
        return output[0] if single else output


def create_research_inference_model(modelData, *, device, precision=32):
    """Create one simulation-owned model; no shared/global model cache is used."""
    if not isinstance(modelData, Mapping):
        raise ValueError('Model data must be a mapping')
    _validateMetadata(modelData)
    precision = resolve_inference_precision(precision)
    selected = torch.device(device)
    if selected.type not in ('cpu', 'cuda') or selected.type == 'cpu' and selected.index is not None:
        raise ValueError('Research inference device must explicitly be cpu or cuda')
    if selected.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Research CUDA inference requires an available CUDA device')
    if selected.type == 'cuda':
        from .gpu.plugins import effective_analysis_precision
        precision = effective_analysis_precision('NNA', precision)
    if precision==8:
        from .nna_fp8 import require_fp8_device
        require_fp8_device(selected)
    validateModelState(modelData, modelData.get('stateDict'))
    dtype = torch.float16 if precision == 16 else torch.float32
    required = sum(value.numel() for value in modelData['stateDict'].values()) * (2 if precision == 16 else 4)
    conversion = 0
    if precision==8:
        from .nna_fp8 import estimate_fp8_memory
        required,conversion,_ = estimate_fp8_memory(modelData)
    if selected.type == 'cuda' and required+conversion >= int(torch.cuda.mem_get_info(selected)[0] * .7):
        raise MemoryError('Research NNA weights exceed current available CUDA-memory budget')
    if precision==8:
        from .nna_fp8 import FP8Model
        model = FP8Model(modelData,selected)
    else:
        model = _Model(modelData, device=selected, dtype=dtype)
        model.load_state_dict(modelData['stateDict'], strict=True)
    model.eval()
    if precision in (8,16):
        try:
            # Support is architecture/backend/device specific. Probe the actual
            # native half model once, with no alternate dtype/device fallback.
            probe = torch.zeros((1,modelData['nKlines'],model.inputSize),device=selected,
                                dtype=torch.float32 if precision==8 else dtype)
            with torch.inference_mode():
                checked = model(probe)
            if checked.dtype != (torch.float32 if precision==8 else torch.float16) or checked.device != probe.device or checked.shape != (1,1):
                raise RuntimeError('Native low-precision model returned an incompatible output')
            if not bool(torch.isfinite(checked).all()):
                raise RuntimeError('Native low-precision model produced nonfinite output during its support check')
            if selected.type == 'cuda':
                torch.cuda.synchronize(selected)
            del probe,checked
        except (RuntimeError,NotImplementedError) as error:
            raise RuntimeError('Research FP' + str(precision) + ' inference is unavailable for ' + modelData['neuralNetworkType'] +
                               ' on ' + str(selected) + ': ' + str(error)) from error
    result = ResearchInferenceModel(model, modelData['nKlines'], str(selected), precision)
    result.parameter_bytes = required
    return result
