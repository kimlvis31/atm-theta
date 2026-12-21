"""Simulation-only independent indicator work around ordered recurrences."""
import torch

from .analysis import _HEADER
from .plugins import get_plugin
from .precision import effective_analysis_precision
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
        precision = effective_analysis_precision(precision)
        self.analysis, self.precision, self.device, self.serial = analysis, precision, device, serial
        plugin = get_plugin(analysis)
        self.source_builder = getattr(plugin, 'build_parallel_source', None)
        self.metadata = plugin.PARALLEL
        source_name = self.metadata.get('source')
        self.path = plugin.PATH / source_name if source_name is not None else None
        self.parallel_available = self.path.is_file() if self.path is not None else self.source_builder is not None
        scratch = self.metadata.get('scratch', 0)
        if callable(scratch):
            self.scratch_rows = scratch(parameters)
        elif isinstance(scratch, int):
            self.scratch_rows = scratch
        else:
            self.scratch_rows = int(parameters[int(scratch)]) if parameters is not None else 0
        self.stages = None
        self.serial_source = None

    def workspace_bytes(self, total, count):
        return total * self.scratch_rows * (8 if self.precision==64 else 4) if self.parallel_available and count >= self.minimum_bars else 0

    def _source(self):
        if self.source_builder is not None:
            body = self.source_builder()
        elif self.analysis in ('STS', 'MFI'):
            from .tick_inputs import indicator_header
            header = indicator_header(self.analysis).replace('int i,int samples)', 'int i,int samples,int offset=0)')
            header = header.replace('real previous,bool *ready)', 'real previous,bool *ready,int offset=0)')
            header = header.replace('if(i<samples)', 'if(i+offset<samples)').replace('if(i<samples-1)', 'if(i+offset<samples-1)')
            body = header + self.path.read_text(encoding='utf-8')
        else:
            from .parallel_sources import build_source
            body = build_source(self.analysis,self.path)
        source = 'typedef ' + ('double' if self.precision == 64 else 'float') + ' real;\n' + body
        if self.precision==16:
            from .analysis_fp16 import apply_fp16_source
            from .precision import require_precision
            require_precision('simulation', self.precision, device=self.device)
            source = apply_fp16_source(source,self.analysis,kind='parallel')
        return source

    def prepare_required_pair(self, serial_source):
        """Only callers with a proven first parallel batch may prepare both."""
        from .runtime import compile_pair
        source = self._source()
        names = self.metadata['stages']
        self.serial,first = compile_pair(((serial_source,'generate_analysis'),(source,names[0])),device=self.device)
        self.stages = (first,) + tuple(compile_kernel(source,name,device=self.device) for name in names[1:])

    def __call__(self, grid, block, args):
        total, start = args[5].value, args[-2].value
        count = total - start
        if count < self.minimum_bars or not self.parallel_available:
            if self.serial is None:
                source = self.serial_source() if callable(self.serial_source) else self.serial_source
                self.serial = compile_kernel(source, 'generate_analysis', device=self.device)
            self.serial(grid = grid, block = block, args = args)
            return
        if self.stages is None:
            names = self.metadata['stages']
            source = self._source()
            self.stages = tuple(compile_kernel(source, name, device = self.device) for name in names)
        output = args[4]
        scratch = torch.empty((self.scratch_rows, total), dtype = output.dtype, device = output.device) if self.scratch_rows else output.new_empty(0)
        arguments = (*args, scratch)
        sizes = {'bars': ((count + 127) // 128, 128),
                 'allbars': ((total + 127) // 128, 128),
                 'fields': ((count * 4 + 127) // 128, 128),
                 'serial': (1, 32), 'four': (4, 32), 'ten': (10, 32)}
        schedule = self.metadata['launches']
        launches = tuple(schedule(total, count)) if callable(schedule) else tuple(sizes[name] for name in schedule)
        if len(launches) != len(self.stages):
            raise ValueError('Parallel CUDA stage/launch count mismatch: ' + str(self.analysis))
        for kernel, (stage_grid, stage_block) in zip(self.stages, launches):
            kernel(grid = stage_grid, block = stage_block, args = arguments)
