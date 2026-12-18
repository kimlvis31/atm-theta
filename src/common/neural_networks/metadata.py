"""Model metadata validation without loading a tensor runtime."""
from collections.abc import Mapping
import math

from .features import validateInputs


def _positiveInteger(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def _validateMetadata(metadata):
    if not isinstance(metadata, Mapping):
        raise ValueError('Model metadata must be a mapping')
    if type(metadata.get('formatVersion')) is not int or metadata['formatVersion'] not in (1, 2):
        raise ValueError('Unsupported model formatVersion')
    if metadata['formatVersion'] == 2:
        if metadata.get('analysisScope') not in ('interval', 'combined'):
            raise ValueError('analysisScope must be interval or combined for formatVersion 2')
        validateInputs(metadata.get('inputs'), metadata['analysisScope'])
        if 'minInterval' in metadata:
            if metadata['analysisScope'] != 'combined':
                raise ValueError('minInterval is only supported for combined models')
            _value = metadata['minInterval']
            try:
                _valid = type(_value) in (int, float) and math.isfinite(_value) and _value >= 0
            except OverflowError:
                _valid = False
            if not _valid:
                raise ValueError('minInterval must be finite nonnegative seconds')
    if metadata.get('neuralNetworkType') not in ('MLP', 'CNN', 'RNN'):
        raise ValueError('neuralNetworkType must be MLP, CNN or RNN')
    _positiveInteger(metadata.get('nKlines'), 'nKlines')
    _positiveInteger(metadata.get('hiddenSize'), 'hiddenSize')
    if metadata.get('device', 'auto') not in ('cpu', 'cuda', 'cuda:0', 'auto'):
        raise ValueError('device must be cpu, cuda, cuda:0 or auto')
