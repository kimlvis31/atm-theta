"""CUDA-only volume profile metadata, smoothing and boundary selection."""
import ctypes
from pathlib import Path

import torch

from .runtime import compile_kernel




def compute_ivp(klines, precisions, params, *, max_profile_bytes, max_output_bytes):
    from .analysis import _HEADER
    values = dict(params)
    values.pop('analysisCode', None)
    samples, gamma, delta, prominence, distance, height = (values[name] for name in
        ('nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height'))
    digits = precisions['price']
    bars, stride = klines.shape
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu'
    source = 'typedef double real;\n' + _HEADER + path.read_text(encoding = 'utf-8')
    metadata_kernel = compile_kernel(source, 'ivp_metadata', device = klines.device)
    update = compile_kernel(source, 'update_ivp_profile', device = klines.device)
    filtering = compile_kernel(source, 'ivp_filter', device = klines.device)
    boundaries = compile_kernel(source, 'ivp_boundaries', device = klines.device)
    metadata = torch.empty((bars, 3), dtype = torch.float64, device = klines.device)
    metadata_kernel(1, 1, (klines, metadata, ctypes.c_int(bars), ctypes.c_int(stride), ctypes.c_int(samples), ctypes.c_int(digits), ctypes.c_double(gamma)))
    # Only allocation/launch metadata crosses to the host; profiles remain CUDA.
    layouts = metadata.cpu().tolist()
    output = torch.full((10, bars), float('nan'), dtype = torch.float64, device = klines.device)
    empty = torch.empty(0, dtype = torch.float64, device = klines.device)
    previous = None
    old_height = 0
    for index, (division, bin_count, opened) in enumerate(layouts):
        bins = int(bin_count)
        if bins < 0:
            raise ValueError('math domain error: IVP requires positive logarithm arguments')
        if bins == 0:
            previous = None
            continue
        required = bins * (8 + 8 + 4 + 1) + (0 if previous is None else previous.numel() * 8)
        if required > max_profile_bytes:
            raise ValueError('IVP CUDA profiles and peak workspace exceed max_profile_bytes')
        if previous is None and bool(torch.isnan(klines[index - samples + 1:index + 1][:, [7, 4, 3]]).any()):
            continue
        mode = 0 if previous is None else 1 if previous.numel() == bins and old_height == division else 2
        current = torch.empty(bins, dtype = torch.float64, device = klines.device)
        update((bins + 127) // 128, 128, (klines, empty if previous is None else previous, current,
            *(ctypes.c_int(value) for value in (index, stride, samples, bins, 0 if previous is None else previous.numel())),
            ctypes.c_double(division), ctypes.c_double(old_height), ctypes.c_int(digits), ctypes.c_int(mode), ctypes.c_double(1 - 1 / samples)))
        if opened != opened and bool(current.sum() != 0):
            raise TypeError('IVP opening price is missing')
        smooth = torch.empty_like(current)
        candidates = torch.empty(bins, dtype = torch.int32, device = klines.device)
        selected = torch.empty(bins, dtype = torch.uint8, device = klines.device)
        filtering((bins + 127) // 128, 128, (current, smooth, ctypes.c_int(bins), ctypes.c_double(delta)))
        boundaries(1, 1, (smooth, candidates, selected, output,
            *(ctypes.c_int(value) for value in (bars, index, bins)), ctypes.c_double(division), ctypes.c_double(opened),
            ctypes.c_int(digits), ctypes.c_double(prominence), ctypes.c_int(distance), ctypes.c_double(height)))
        previous = current
        old_height = division
    return {f'NB{index}': output[index] for index in range(10)}
