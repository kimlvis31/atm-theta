"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'SMA'
MIN_PRECISION = 32

def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('SMA',)
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 3, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_moving_average_source
    return build_moving_average_source(CODE, PATH / PARALLEL['source'])
