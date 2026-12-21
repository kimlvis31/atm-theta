"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'NES'

def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch_sources import build_batch_source
    return build_batch_source(CODE, parallel=parallel)


def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('NETNOTIONAL', 'NES', 'NES_ABSMA', 'NES_ABSMAREL')
REQUIRED = ('aggTrade',)
STATE = ('average', 'absolute', 'ready')
MOVING_AVERAGE = False
STATE_SIZE = 3
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 0, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
