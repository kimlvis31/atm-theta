"""Simulation-only independent indicator work around ordered recurrences."""
from pathlib import Path

import torch

from .analysis import _HEADER, _PACKAGES
from .runtime import compile_kernel


class ParallelIndicatorKernel:
    """Preserve the continuation ABI and state layout, including small previews.

    Small batches use the canonical serial kernel to avoid three launch costs.
    Temporary vectors are bounded by the current chunk. Stateful arithmetic
    remains ordered and the established scalar kernel handles small previews.
    Kernels are compiled lazily; the optimization never changes single-run caches.
    """
    minimum_bars = 128

    def __init__(self, analysis, precision, device, serial, parameters = None):
        self.analysis, self.precision, self.device, self.serial = analysis, precision, device, serial
        package = _PACKAGES[analysis][0]
        self.path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis' / package / 'simulation_parallel.cu'
        self.parallel_available = analysis != 'STS' or self.path.is_file()
        self.scratch_rows = {'STS': 5, 'MFI': 0, 'BOL': 1, 'DMIxADX': 3,
                             'WOI': 0, 'NES': 0}.get(analysis, int(parameters[1]) if parameters is not None and analysis == 'MMACD' else 0)
        self.stages = None

    def workspace_bytes(self, total, count):
        return total * self.scratch_rows * (self.precision // 8) if self.parallel_available and count >= self.minimum_bars else 0

    def __call__(self, grid, block, args):
        total, start = args[5].value, args[-2].value
        count = total - start
        if count < self.minimum_bars or not self.parallel_available:
            self.serial(grid = grid, block = block, args = args)
            return
        if self.stages is None:
            if self.analysis in ('STS', 'MFI'):
                header = _HEADER.replace('int i,int samples)', 'int i,int samples,int offset=0)')
                header = header.replace('real previous,bool *ready)', 'real previous,bool *ready,int offset=0)')
                header = header.replace('if(i<samples)', 'if(i+offset<samples)').replace('if(i<samples-1)', 'if(i+offset<samples-1)')
                body = header + self.path.read_text(encoding = 'utf-8')
                names = ('sts_prepare', 'sts_recurrences', 'sts_finalize') if self.analysis == 'STS' else (
                    'mfi_prepare', 'mfi_recurrence', 'mfi_finalize')
            else:
                from .parallel_sources import build_source
                body = build_source(self.analysis, self.path)
                names = ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize')
                if self.analysis == 'MMACD':
                    names = ('parallel_prepare', 'parallel_pairs', 'parallel_recurrence', 'parallel_finalize')
                elif self.analysis == 'BOL':
                    names = ('parallel_recurrence', 'parallel_deviation', 'parallel_fill')
            source = 'typedef ' + ('double' if self.precision == 64 else 'float') + ' real;\n' + body
            self.stages = tuple(compile_kernel(source, name, device = self.device) for name in names)
        output = args[4]
        scratch = torch.empty((self.scratch_rows, total), dtype = output.dtype, device = output.device) if self.scratch_rows else output.new_empty(0)
        arguments = (*args, scratch)
        bars_grid = (count + 127) // 128
        if self.analysis == 'MMACD':
            launches = ((10, 32), (bars_grid, 128), (1, 32), (bars_grid, 128))
        elif self.analysis == 'BOL':
            launches = ((1, 32), (bars_grid, 128), (1, 32))
        else:
            launches = (((total + 127) // 128 if self.analysis in ('STS', 'DMIxADX') else bars_grid, 128),
                        (4 if self.analysis == 'STS' else 1, 32), (bars_grid, 128))
        for kernel, (stage_grid, stage_block) in zip(self.stages, launches):
            kernel(grid = stage_grid, block = stage_block, args = arguments)
