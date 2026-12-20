"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'MFI'
MIN_PRECISION = 32

def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source

FIELDS = ('TP', 'MF', 'MFI', 'MFI_DEVABSMA', 'MFI_DEVABSMAREL')
REQUIRED = ('kline',)
STATE = ('previous', 'absolute')
MOVING_AVERAGE = False
STATE_SIZE = 2
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 0, 'stages': ('mfi_prepare', 'mfi_recurrence', 'mfi_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1
