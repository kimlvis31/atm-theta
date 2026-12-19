"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'BOL'
FIELDS = ('MA', 'BOLLOW', 'BOLHIGH')
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 1, 'stages': ('parallel_recurrence', 'parallel_deviation', 'parallel_fill'), 'launches': ('serial', 'bars', 'serial')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
