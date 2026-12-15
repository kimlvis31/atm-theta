"""Ordered model features shared by live analysis and simulation."""
import re

def _fieldIndexes(target):
    from common import constants
    _prefix = {'kline': 'KLINDEX_', 'depth': 'DEPTHINDEX_',
               'aggTrade': 'ATINDEX_', 'metric': 'METRICINDEX_'}[target]
    return {_name[len(_prefix):]: _value for _name, _value in vars(constants).items()
            if _name.startswith(_prefix) and type(_value) is int}


def validateInputs(inputs):
    """Reject malformed feature specifications without loading analysis modules."""
    if not isinstance(inputs, list) or not inputs:
        raise ValueError('inputs must be a nonempty ordered list')
    for _spec in inputs:
        if not isinstance(_spec, dict) or set(_spec) - {'source', 'target', 'field', 'intervalID', 'normalization'}:
            raise ValueError('Invalid input specification keys')
        _source = _spec.get('source')
        _target = _spec.get('target')
        _field = _spec.get('field')
        if _source not in ('raw', 'aggregated', 'analysis'):
            raise ValueError('Input source must be raw, aggregated or analysis')
        if not isinstance(_field, str) or not _field or _field.strip() != _field:
            raise ValueError('Input field must be a nonempty string')
        _interval = _spec.get('intervalID', 0 if _source == 'raw' else None)
        if type(_interval) is not int or _interval not in range(15) or (_source == 'raw' and _interval != 0):
            raise ValueError('Input intervalID must be a supported integer interval; raw requires 0')
        if _spec.get('normalization') not in ('none', 'minmax', 'zscore', 'maxabs'):
            raise ValueError('Invalid input normalization')
        if _source == 'analysis':
            if not isinstance(_target, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*(?:_[0-9]+)?', _target):
                raise ValueError('Invalid analysis target')
            if _target.split('_')[0].upper() == 'NNA':
                raise ValueError('Neural network inputs cannot reference another NNA')
        elif _target not in ('kline', 'depth', 'aggTrade', 'metric') or _field.upper() not in _fieldIndexes(_target):
            raise ValueError('Invalid market data input target or field')
