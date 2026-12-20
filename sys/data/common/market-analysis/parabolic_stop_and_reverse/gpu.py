"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'PSAR'
FIELDS = ('PD', 'PDReversed', 'AF', 'EP', 'PSAR', 'DCC')
# CPU linearize hides DCC until PSAR exists; generate/state retains the counter.
LINEARIZED_VALIDITY = {'DCC': ('PSAR',)}
REQUIRED = ('kline',)
STATE = ('direction', 'af', 'ep', 'psar', 'mode', 'dcc')
MOVING_AVERAGE = False
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 5, 'stages': ('parallel_prepare', 'parallel_recurrence'), 'launches': ('bars', 'serial')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_hook_source
    return build_hook_source(CODE, PATH / PARALLEL['source'])
