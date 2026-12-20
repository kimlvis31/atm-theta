"""Native E4M3 inference for supported Research CUDA devices only.

Every learned matrix product uses FP8 operands and FP32 accumulation. Bias,
nonlinearities and pooling use FP32. No CPU/FP16/FP32 GEMM fallback is provided.
Input rows are scaled independently, so quantization never depends on other
examples in the inference batch. Saved FP32 weights remain untouched.
"""
from copy import deepcopy

import torch


def require_fp8_device(device):
    selected = torch.device(device)
    if selected.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Native Research FP8 inference requires a supported CUDA device; CPU FP8 is unavailable')
    capability = torch.cuda.get_device_capability(selected)
    if capability < (8,9) or not hasattr(torch,'float8_e4m3fn') or not callable(getattr(torch,'_scaled_mm',None)):
        raise RuntimeError('Native Research FP8 inference requires CUDA compute capability >=8.9 and torch._scaled_mm; received ' + str(capability))


def _aligned(value):
    return (value+15)//16*16


def _shapes(metadata):
    fields = len(metadata['inputs']) if metadata['formatVersion']==2 else 6
    hidden = metadata['hiddenSize']
    kind = metadata['neuralNetworkType']
    shapes = [(hidden,metadata['nKlines']*fields)] if kind=='MLP' else (
        [(hidden,fields*3)] if kind=='CNN' else [(hidden,fields),(hidden,hidden)])
    return [*shapes,(1,hidden)]


def estimate_fp8_memory(metadata):
    shapes = _shapes(metadata)
    parameters = sum(_aligned(rows)*_aligned(columns)+4*rows+8 for rows,columns in shapes)
    # Weight conversion holds an FP32 staging matrix and its arithmetic
    # temporaries before publishing one compact FP8 buffer.
    conversion = 3*max(_aligned(rows)*_aligned(columns)*4 for rows,columns in shapes)
    padding = sum(15*_aligned(columns)*5+30*_aligned(rows)*4 for rows,columns in shapes)
    return parameters,conversion,padding


def _scale(maximum):
    return torch.where(maximum==0,torch.ones_like(maximum),maximum/448).clamp_min(torch.finfo(torch.float32).tiny)


class _FP8Linear(torch.nn.Module):
    def __init__(self, weight, bias, device):
        super().__init__()
        self.out_features,self.in_features = weight.shape
        padded = torch.zeros((_aligned(self.out_features),_aligned(self.in_features)),dtype=torch.float32,device=device)
        padded[:self.out_features,:self.in_features].copy_(weight)
        scale = _scale(padded.abs().amax())
        quantized = (padded/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        self.register_buffer('weight',quantized)
        self.register_buffer('scale',scale)
        self.register_buffer('one',torch.ones((),dtype=torch.float32,device=device))
        self.register_buffer('bias',bias.to(device=device,dtype=torch.float32,copy=True))

    def forward(self, value):
        rows = len(value)
        prepared = torch.zeros((_aligned(rows),self.weight.shape[1]),dtype=torch.float32,device=value.device)
        prepared[:rows,:self.in_features].copy_(value)
        scale = _scale(prepared.abs().amax(dim=1,keepdim=True))
        quantized = (prepared/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        product = torch._scaled_mm(quantized,self.weight.t(),scale_a=self.one,scale_b=self.scale,
                                   out_dtype=torch.float32,use_fast_accum=False)
        # Older native _scaled_mm versions return (output, amax).
        if isinstance(product,tuple):
            product = product[0]
        result = product[:rows,:self.out_features]
        result.mul_(scale[:rows]).add_(self.bias)
        return result


class FP8Model(torch.nn.Module):
    def __init__(self, metadata, device):
        super().__init__()
        self.neuralNetworkType = metadata['neuralNetworkType']
        self.nKlines = metadata['nKlines']
        self.inputs = deepcopy(metadata.get('inputs')) if metadata['formatVersion']==2 else None
        self.inputSize = len(self.inputs) if self.inputs is not None else 6
        self.analysisScope = metadata['analysisScope'] if metadata['formatVersion']==2 else 'interval'
        self.minInterval = metadata.get('minInterval',0 if self.analysisScope=='combined' else None)
        weights = metadata['stateDict']
        if self.neuralNetworkType in ('MLP','CNN'):
            self.hidden = _FP8Linear(weights['hidden.weight'].flatten(start_dim=1),weights['hidden.bias'],device)
        else:
            self.input = _FP8Linear(weights['hidden.weight_ih_l0'],weights['hidden.bias_ih_l0'],device)
            self.recurrent = _FP8Linear(weights['hidden.weight_hh_l0'],weights['hidden.bias_hh_l0'],device)
        self.output = _FP8Linear(weights['output.weight'],weights['output.bias'],device)
        self.parameter_bytes,_,self.inference_workspace_fixed_bytes = estimate_fp8_memory(metadata)

    def getInputs(self):
        return deepcopy(self.inputs)

    def getAnalysisScope(self):
        return self.analysisScope

    def getMinInterval(self):
        return self.minInterval

    def forward(self, value):
        if value.ndim!=3 or tuple(value.shape[1:])!=(self.nKlines,self.inputSize):
            raise ValueError('FP8 model input must match [batch,nKlines,inputSize]')
        if self.neuralNetworkType=='MLP':
            hidden = self.hidden(value.flatten(start_dim=1)).relu_()
        elif self.neuralNetworkType=='CNN':
            # Conv1d(C,H,kernel=3,padding=1): preserve [channel,kernel] order.
            windows = torch.nn.functional.pad(value.transpose(1,2),(1,1)).unfold(2,3,1)
            patches = windows.permute(0,2,1,3).reshape(-1,self.inputSize*3)
            hidden = self.hidden(patches).relu_().reshape(len(value),self.nKlines,-1).mean(dim=1)
        else:
            hidden = value.new_zeros((len(value),self.output.in_features))
            # Keep only a bounded input-projection tile and the current state;
            # no [batch,full window,hidden] recurrent output is retained.
            for start in range(0,self.nKlines,32):
                count = min(32,self.nKlines-start)
                projected = self.input(value[:,start:start+count].reshape(-1,self.inputSize)).reshape(len(value),count,-1)
                for position in range(count):
                    hidden = torch.tanh(projected[:,position]+self.recurrent(hidden))
        return torch.sigmoid(self.output(hidden))
