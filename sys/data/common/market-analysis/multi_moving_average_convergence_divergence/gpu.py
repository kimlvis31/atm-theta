"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'MMACD'

def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch_sources import build_batch_source
    return build_batch_source(CODE, parallel=parallel)


def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('MMACD', 'SIGNAL', 'MSDELTA', 'MSDELTA_ABSMA', 'MSDELTA_ABSMAREL')
REQUIRED = ('kline',)
STATE = ('signal', 'previous', 'absolute', 'values[0]', 'values[1]', 'values[2]', 'values[3]', 'values[4]', 'values[5]', 'values[6]', 'values[7]', 'values[8]', 'values[9]', 'ready[0]', 'ready[1]', 'ready[2]', 'ready[3]', 'ready[4]', 'ready[5]', 'ready[6]', 'ready[7]', 'ready[8]', 'ready[9]')
MOVING_AVERAGE = False
STATE_SIZE = 23
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': '1', 'stages': ('parallel_prepare', 'parallel_pairs', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('ten', 'bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = (('real values[10];bool ready[10];', 'real values[10]={};bool ready[10]={};'),)


def lookback(parameters):
    return max(parameters['activatedMAs']) + 1

PREVIEW_FIELDS = 1
