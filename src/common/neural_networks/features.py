"""Ordered model features shared by live analysis and simulation."""
import re
import math
from functools import lru_cache

import torch

@lru_cache(maxsize = 4)
def _fieldIndexes(target):
    from common import constants
    _prefix = {'kline': 'KLINDEX_', 'depth': 'DEPTHINDEX_',
               'aggTrade': 'ATINDEX_', 'metric': 'METRICINDEX_'}[target]
    return {_name[len(_prefix):]: _value for _name, _value in vars(constants).items()
            if _name.startswith(_prefix) and type(_value) is int}


def validateInputs(inputs, analysisScope = 'interval'):
    """Reject malformed feature specifications without loading analysis modules."""
    if not isinstance(inputs, list) or not inputs:
        raise ValueError('inputs must be a nonempty ordered list')
    for _spec in inputs:
        if not isinstance(_spec, dict) or set(_spec) - {'source', 'target', 'field', 'intervalID', 'normalization'}:
            raise ValueError('Invalid input specification keys')
        _source = _spec.get('source')
        _target = _spec.get('target')
        _field = _spec.get('field')
        if _source not in ('raw', 'aggregated', 'analysis', 'combined'):
            raise ValueError('Invalid input source')
        if not isinstance(_field, str) or not _field or _field.strip() != _field:
            raise ValueError('Input field must be a nonempty string')
        _interval = _spec.get('intervalID', 0 if _source == 'raw' else None)
        if _source == 'combined':
            if 'intervalID' in _spec or analysisScope != 'combined':
                raise ValueError('Combined inputs require combined scope and no intervalID')
        elif type(_interval) is not int or _interval not in range(15) or (_source == 'raw' and _interval != 0):
            raise ValueError('Input intervalID must be a supported integer interval; raw requires 0')
        if _spec.get('normalization') not in ('none', 'minmax', 'zscore', 'maxabs'):
            raise ValueError('Invalid input normalization')
        if _source in ('analysis', 'combined'):
            if not isinstance(_target, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*(?:_[0-9]+)?', _target):
                raise ValueError('Invalid analysis target')
            if _target.split('_')[0].upper() == 'NNA' and (_source == 'combined' or analysisScope != 'combined'):
                raise ValueError('Only combined models may reference interval NNA inputs')
        elif _target not in ('kline', 'depth', 'aggTrade', 'metric') or _field.upper() not in _fieldIndexes(_target):
            raise ValueError('Invalid market data input target or field')
    if analysisScope == 'interval' and len({_spec['intervalID'] for _spec in inputs if _spec['source'] in ('aggregated', 'analysis')}) > 1:
        raise ValueError('Interval model inputs must reference a single intervalID')


def buildInputTensor(inputs, nKlines, timestamp, dataRaw, dataAggregated, dataCombined = None):
    """Take each feature's latest N observations through the current minute."""
    if type(nKlines) is not int or nKlines < 1 or type(timestamp) is not int:
        raise ValueError('nKlines and timestamp must be valid integers')
    from common import auxiliaries
    validateInputs(inputs, 'combined')
    _columns = []
    for _spec in inputs:
        _source, _target, _field = _spec['source'], _spec['target'], _spec['field']
        if _source == 'raw':
            _history = (dataRaw or {}).get(_target, {})
        elif _source == 'combined':
            _history = (dataCombined or {}).get(_target, {})
        else:
            _container = (dataAggregated or {}).get(_spec['intervalID'], {})
            if not isinstance(_container, dict):
                return None
            _history = _container.get(_target, {})
        if not isinstance(_history, dict):
            return None
        if _source == 'combined':
            # The scheduler passes only results available at its execution time.
            _timestamps = sorted(_ts for _ts in _history if type(_ts) in (int, float) and math.isfinite(_ts))[-nKlines:]
        else:
            _interval = 0 if _source == 'raw' else _spec['intervalID']
            _current = auxiliaries.getNextIntervalTickTimestamp(intervalID = _interval, timestamp = timestamp, nTicks = 0)
            _timestamps = list(reversed(auxiliaries.getTimestampList_byNTicks(intervalID = _interval, timestamp = _current, nTicks = nKlines)))
        if len(_timestamps) != nKlines:
            return None
        _values = []
        for _ts in _timestamps:
            _row = _history.get(_ts)
            _fieldIndex = None if _source in ('analysis', 'combined') else _fieldIndexes(_target)[_field.upper()]
            try:
                _value = _row[_field] if _fieldIndex is None else _row[_fieldIndex]
                if _value is None or isinstance(_value, (str, bytes)) and not _value.strip():
                    return None
                _number = float(_value)
            except (KeyError, IndexError, TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(_number):
                return None
            _values.append(_number)
        _column = torch.tensor(_values, dtype = torch.float64, device = 'cpu')
        _normalization = _spec['normalization']
        if _normalization == 'minmax':
            _offset, _scale = _column.min(), _column.max() - _column.min()
        elif _normalization == 'zscore':
            _offset, _scale = _column.mean(), _column.std(unbiased = False)
        elif _normalization == 'maxabs':
            _offset, _scale = 0, _column.abs().max()
        else:
            _offset, _scale = 0, 1
        _column = torch.zeros_like(_column) if _scale == 0 else (_column - _offset) / _scale
        _columns.append(_column)
    _tensor = torch.stack(_columns, dim = 1).to(dtype = torch.float32)
    return _tensor if torch.isfinite(_tensor).all().item() else None


def evaluateNNA(model, timestamp, dataRaw, dataAggregated, dataCombined, alpha, beta):
    """Evaluate configured features and apply the established NNA score curve."""
    _inputs = model.getInputs()
    if _inputs is None:
        raise ValueError('Configured feature evaluation requires a formatVersion 2 model')
    if type(alpha) not in (float, int) or not 0.01 <= alpha <= 1:
        raise ValueError('Invalid NNA alpha')
    if type(beta) is not int or not 2 <= beta <= 20:
        raise ValueError('Invalid NNA beta')
    _tensor = buildInputTensor(_inputs, model.getNKlines(), timestamp, dataRaw, dataAggregated, dataCombined)
    if _tensor is None:
        return None
    _output = float(model.forward(inputData = _tensor)[0]) * 2 - 1
    if not math.isfinite(_output):
        return None
    _score = abs(round(math.atan(pow(_output / alpha, beta)) * 2 / math.pi, 5))
    return _score if _output >= 0 else -_score
