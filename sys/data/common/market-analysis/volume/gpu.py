"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'VOL'


def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch import build_batch_source
    return build_batch_source(CODE, PATH / 'simulation_batch.cu', parallel=parallel)

def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('MA_BASE', 'MA_QUOTE', 'MA_BASETB', 'MA_QUOTETB')
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 24
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 12, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('fields', 'serial', 'fields')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 4


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_moving_average_source
    return build_moving_average_source(CODE, PATH / PARALLEL['source'], fields = 4)
