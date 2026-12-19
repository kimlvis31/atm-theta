"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'WOI'
FIELDS = ('IMBALANCE', 'WOI', 'WOI_ABSMA', 'WOI_ABSMAREL')
REQUIRED = ('depth',)
STATE = ('average', 'absolute', 'ready')
MOVING_AVERAGE = False
STATE_SIZE = 3
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 0, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
