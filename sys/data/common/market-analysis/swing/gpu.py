"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'SWING'

def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch_sources import build_batch_source
    return build_batch_source(CODE, parallel=parallel)


def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind,
        protected_variables=('timestamp','maxTime','minTime','lastTime'))

FP16_SOURCE = _fp16_source

FIELDS = ('LSTIMESTAMP', 'LSPRICE', 'LSTYPE')
REQUIRED = ('kline',)
STATE = ('maximum', 'minimum', 'maxTime', 'minTime', 'lastTime', 'lastPrice', 'lastType', 'ready', 'lastHigh')
MOVING_AVERAGE = False
STATE_SIZE = 9
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 2, 'stages': ('parallel_prepare', 'parallel_recurrence'), 'launches': ('bars', 'serial')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_hook_source
    return build_hook_source(CODE, PATH / PARALLEL['source'])
