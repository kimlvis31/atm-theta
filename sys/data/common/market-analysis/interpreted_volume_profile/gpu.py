"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'IVP'
MIN_PRECISION = 32
FIELDS = ('NB0', 'NB1', 'NB2', 'NB3', 'NB4', 'NB5', 'NB6', 'NB7', 'NB8', 'NB9')
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = False
STATE_SIZE = 0
PARALLEL = None
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters['nSamples'] - 1

PREVIEW_FIELDS = 1
