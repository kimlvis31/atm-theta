"""CUDA-only IVP entry points and continuation state validation."""
import math
from pathlib import Path

import torch

from .precision import effective_analysis_precision


def _source(precision):
    precision = effective_analysis_precision(precision)
    from .analysis import _HEADER
    from .precision import strategy_precision_source
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu'
    # Prices and allocation metadata always retain the exchange's FP64 grid.
    # FP16 uses half coefficients with FP32 volume accumulation: raw traded
    # volume routinely exceeds half's 65504 maximum.
    prefix = 'typedef double real;\n#define IVP_PRECISION %d\n' % precision
    if precision == 16:
        prefix += strategy_precision_source(16)
    return prefix + _HEADER + path.read_text(encoding = 'utf-8')


def compute_ivp(klines, precisions, params, *, max_profile_bytes, max_output_bytes, precision=64):
    from .streaming_ivp import compute_ivp_many
    return compute_ivp_many([(klines, precisions, params)], max_profile_bytes=max_profile_bytes,
        max_output_bytes=max_output_bytes, precision=precision)[0]

class StreamingIVP:
    """Research IVP recurrence over chronological, nonoverlapping CUDA chunks.

    Only the finite initialization window, the previous CUDA profile and running
    price metadata survive a call. Metadata and profile are separate GPU state:
    the historical maximum cannot be reconstructed from a finite input window.
    Host values describe profile allocation/launch layout only, as in compute_ivp.
    A preview advances private state and leaves every committed tensor untouched.
    """
    def __init__(self, parameters, precisions, *, precision, device, max_bytes):
        precision = effective_analysis_precision(precision)
        if precision == 16:
            from .precision import require_precision
            require_precision('simulation', precision, device=device)
        if type(precision) is not int or precision not in (16, 32, 64):
            raise ValueError('IVP precision must be 16, 32 or 64')
        self.precision = precision
        self.dtype = torch.float64 if precision == 64 else torch.float32
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('IVP streaming max_bytes must be a positive integer')
        self.device = torch.device('cuda', device) if type(device) is int else torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('IVP continuation requires CUDA; CPU fallback is disabled')
        self.digits = precisions.get('price')
        if type(self.digits) is not int or not 0 <= self.digits <= 12:
            raise ValueError('IVP price precision must be an integer from 0 to 12')
        values = dict(parameters)
        values.pop('analysisCode', None)
        values.pop('lineIndex', None)
        names = ('nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height')
        if set(values) != set(names):
            raise ValueError('IVP requires exactly ' + ', '.join(sorted(names)))
        self.samples, self.gamma, self.delta, self.prominence, self.distance, self.height = (values[name] for name in names)
        if type(self.samples) is not int or not 1 < self.samples < 16777216:
            raise ValueError('IVP nSamples must be an integer from 2 to 16777215')
        if type(self.distance) is not int or not 1 <= self.distance <= 100:
            raise ValueError('IVP distance must be an integer from 1 to 100')
        for name, value, lower, upper in (('gammaFactor', self.gamma, .005, .1), ('deltaFactor', self.delta, .1, 10.),
                ('prominence', self.prominence, .01, 1.), ('height', self.height, 0., 1.)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f'IVP {name} must be finite and in [{lower}, {upper}]')
        self.lookback = self.samples - 1
        self.max_bytes = max_bytes
        if self.lookback * 11 * 8 * 3 > max_bytes:
            raise ValueError('IVP continuation warmup window exceeds max_bytes')
        from .streaming_work import stage_values
        self.metadata_state = stage_values([float('nan'), float('nan'), float('nan'), 0.],
            dtype=torch.float64, device=self.device)
        self.device = self.metadata_state.device
        self.previous_profile = None
        self.profile_metadata = None
        self._division = 0
        self.processed, self.tail = 0, None
        self._empty = torch.empty(0, dtype = self.dtype, device = self.device)

    def advance(self, tables, *, commit=True):
        """Advance chronological rows transactionally using the grouped producer."""
        from .streaming_ivp import advance_ivp_many
        return advance_ivp_many([(self, tables, commit)])[0]

    def preview(self, tables):
        """Evaluate independent forming snapshots of the committed prefix."""
        from .streaming_ivp import advance_ivp_many
        return advance_ivp_many([(self, tables)], preview=True)[0]