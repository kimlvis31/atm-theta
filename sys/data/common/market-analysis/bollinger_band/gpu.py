"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'BOL'


def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch import build_batch_source
    return build_batch_source(CODE, PATH / 'simulation_batch.cu', parallel=parallel)

def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('MA', 'BOLLOW', 'BOLHIGH')
# CPU linearize exposes MA only together with a defined band pair.
LINEARIZED_VALIDITY = {'MA': ('BOLLOW', 'BOLHIGH')}
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 1, 'stages': ('parallel_recurrence', 'parallel_deviation', 'parallel_fill'), 'launches': ('serial', 'bars', 'serial')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
