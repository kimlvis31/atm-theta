"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'NNA'
MIN_PRECISION = 8
FIELDS = ('NNA',)
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = False
STATE_SIZE = 0
PARALLEL = None
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return 0

PREVIEW_FIELDS = 1
