"""Simulation-only parallel independent STS/MFI work around ordered recurrences."""
from pathlib import Path

import torch

from .analysis import _HEADER
from .runtime import compile_kernel


class ParallelIndicatorKernel:
    """Preserve the continuation ABI and state layout, including small previews.

    Small batches use the canonical serial kernel to avoid three launch costs.
    Large STS batches use five temporary vectors, reusing consumed scratch and
    the future aggregate output for divisors. MFI needs no additional vectors.
    Kernels are compiled lazily; the optimization never changes single-run caches.
    """
    minimum_bars = 128

    def __init__(self, analysis, precision, device, serial):
        self.analysis, self.precision, self.device, self.serial = analysis, precision, device, serial
        package = {'STS': 'short_term_scalar', 'MFI': 'money_flow_index'}[analysis]
        self.path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis' / package / 'simulation_parallel.cu'
        self.parallel_available = analysis != 'STS' or self.path.is_file()
        self.stages = None

    def workspace_bytes(self, total, count):
        return total * 5 * (self.precision // 8) if self.analysis == 'STS' and self.parallel_available and count >= self.minimum_bars else 0

    def __call__(self, grid, block, args):
        total, start = args[5].value, args[-2].value
        count = total - start
        if count < self.minimum_bars or not self.parallel_available:
            self.serial(grid = grid, block = block, args = args)
            return
        if self.stages is None:
            header = _HEADER.replace('int i,int samples)', 'int i,int samples,int offset=0)')
            header = header.replace('real previous,bool *ready)', 'real previous,bool *ready,int offset=0)')
            header = header.replace('if(i<samples)', 'if(i+offset<samples)').replace('if(i<samples-1)', 'if(i+offset<samples-1)')
            source = 'typedef ' + ('double' if self.precision == 64 else 'float') + ' real;\n' + header + self.path.read_text(encoding = 'utf-8')
            names = ('sts_prepare', 'sts_recurrences', 'sts_finalize') if self.analysis == 'STS' else (
                'mfi_prepare', 'mfi_recurrence', 'mfi_finalize')
            self.stages = tuple(compile_kernel(source, name, device = self.device) for name in names)
        output = args[4]
        scratch = torch.empty((5, total), dtype = output.dtype, device = output.device) if self.analysis == 'STS' else output.new_empty(0)
        arguments = (*args, scratch)
        self.stages[0](grid = (total + 127) // 128 if self.analysis == 'STS' else (count + 127) // 128,
            block = 128, args = arguments)
        self.stages[1](grid = 4 if self.analysis == 'STS' else 1, block = 32, args = arguments)
        self.stages[2](grid = (count + 127) // 128, block = 128, args = arguments)
