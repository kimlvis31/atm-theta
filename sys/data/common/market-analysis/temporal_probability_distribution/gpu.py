"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'TPD'

def build_batch_source(*, parallel=False):
    from research.core.simulation.gpu.indicator_batch_sources import build_batch_source
    return build_batch_source(CODE, parallel=parallel)


def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('LASTERM_PD', 'TERMSUM_INCREMENTAL', 'TERMSUM_DECREMENTAL', 'BIAS', 'TPD', 'TPD_ABSMA', 'TPD_ABSMAREL')
REQUIRED = ('kline',)
STATE = ('increase', 'decrease', 'value', 'absolute')
MOVING_AVERAGE = False
STATE_SIZE = 4
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 0, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return max(parameters['viewLength'], parameters['nSamples'], parameters['nSamplesMA']) + 1

PREVIEW_FIELDS = 1


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_hook_source
    return build_hook_source(CODE, PATH / PARALLEL['source'])
