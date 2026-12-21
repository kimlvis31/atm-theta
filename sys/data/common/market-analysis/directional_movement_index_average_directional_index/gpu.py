"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'DMIxADX'

def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch_sources import build_batch_source
    return build_batch_source(CODE, parallel=parallel)


def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('DX', 'ADX', 'DMIxADX', 'DMIxADX_ABSMA', 'DMIxADX_ABSMAREL')
REQUIRED = ('kline',)
STATE = ('plusSum', 'minusSum', 'rangeSum', 'adx', 'previous', 'absolute')
MOVING_AVERAGE = False
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 3, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('allbars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
