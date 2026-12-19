"""Device-local, executed capability checks for strategy precision selections."""
import os
import threading

from .precision import resolve_precision, strategy_precision_source
from .runtime import compile_kernel

_checked = set()
_lock = threading.RLock()


def require_precision(kind, precision = None, device = 'cuda'):
    bits = resolve_precision(kind, precision)
    label = kind + ' FP' + str(bits)
    try:
        import torch
        if isinstance(device, bool):
            raise ValueError('CUDA device must be a device index or CUDA device string')
        selected = torch.device('cuda', device) if isinstance(device, int) else torch.device(device)
        if selected.type != 'cuda':
            raise ValueError('an actual CUDA device is required')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        index = torch.cuda.current_device() if selected.index is None else selected.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError('CUDA device index is unavailable')
        selected = torch.device('cuda', index)
        properties = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        key = (os.getpid(), index, str(getattr(properties, 'uuid', properties.name)), capability,
               str(torch.version.cuda), bits)
        with _lock:
            if key in _checked:
                return bits
            source = strategy_precision_source(bits) + '''
extern "C" __global__ void theta_precision_probe(const float *input,float *output) {
    float first,second;theta_quantize_pair(input[0],input[1],first,second);
    output[0]=first;output[1]=second;output[2]=theta_quantize(input[2]);
    output[3]=theta_half_add(input[0],input[2]);
    output[4]=theta_half_mul(input[1],input[2]);
    output[5]=theta_half_sub(input[0],input[2]);
    output[6]=theta_half_ge(input[0],1.0f);output[7]=theta_half_gt(input[0],1.0f);
    output[8]=theta_half_le(input[0],1.0f);output[9]=theta_half_lt(input[0],1.0f);
}
'''
            if bits == 64:
                source += '''
extern "C" __global__ void theta_double_probe(const double *input,double *output) {
    output[0]=input[0]+input[1];
}
'''
            kernel = compile_kernel(source, 'theta_precision_probe', device = selected)
            values = torch.tensor([1.0003, -2., 1.5], dtype = torch.float32, device = selected)
            output = torch.empty(10, dtype = torch.float32, device = selected)
            operands = values.half() if bits == 16 else values
            expected = torch.cat((operands.float(),
                (operands[0] + operands[2]).reshape(1).float(),
                (operands[1] * operands[2]).reshape(1).float(),
                (operands[0] - operands[2]).reshape(1).float(),
                (operands[0] >= 1).reshape(1).float(), (operands[0] > 1).reshape(1).float(),
                (operands[0] <= 1).reshape(1).float(), (operands[0] < 1).reshape(1).float()))
            kernel(1, 1, (values, output))
            torch.cuda.synchronize(index)
            if not torch.equal(output, expected):
                raise RuntimeError('native precision smoke kernel returned incorrect conversion/addition/multiplication values')
            if bits == 64:
                double_kernel = compile_kernel(source, 'theta_double_probe', device = selected)
                double_input = torch.tensor([1., 2. ** -40], dtype = torch.float64, device = selected)
                double_output = torch.empty(1, dtype = torch.float64, device = selected)
                double_kernel(1, 1, (double_input, double_output))
                torch.cuda.synchronize(index)
                if double_output.item() != 1. + 2. ** -40:
                    raise RuntimeError('FP64 arithmetic smoke kernel returned an incorrect value')
            _checked.add(key)
        return bits
    except Exception as error:
        raise RuntimeError(label + ' is unsupported on ' + str(device) + ': ' + str(error) +
                           '. Select a precision supported by this device and NVRTC; no fallback was applied.') from error
