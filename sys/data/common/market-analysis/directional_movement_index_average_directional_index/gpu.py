"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'DMIxADX'
FIELDS = ('DX', 'ADX', 'DMIxADX', 'DMIxADX_ABSMA', 'DMIxADX_ABSMAREL')
REQUIRED = ('kline',)
STATE = ('plusSum', 'minusSum', 'rangeSum', 'adx', 'previous', 'absolute')
MOVING_AVERAGE = False
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 3, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('allbars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
