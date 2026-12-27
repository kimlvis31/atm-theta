"""Ordered model features shared by live analysis and simulation."""
import re
import math
import weakref
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_NNA_OBSERVER = ContextVar('nna_input_observer', default = None)


@contextmanager
def observeNNA(observer):
    """Scope a best-effort scalar observer to this Live evaluation context."""
    token = _NNA_OBSERVER.set(observer)
    try:
        yield
    finally:
        _NNA_OBSERVER.reset(token)


def _observeNNA(model, inputStatus, outputStatus):
    observer = _NNA_OBSERVER.get()
    if observer is not None:
        try:
            observer(model, inputStatus, outputStatus)
        except Exception:
            pass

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


def _inputNumber(row, field):
    try:
        _value = row[field]
        if _value is None or isinstance(_value, (str, bytes)) and not _value.strip():
            return None
        _number = float(_value)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None
    return _number if math.isfinite(_number) else None


def _normalizeColumn(values, normalization, usesNumpyInput = False):
    if usesNumpyInput:
        _column = np.asarray(values, dtype = np.float64)
        if normalization == 'minmax':
            _offset, _scale = _column.min(), _column.max() - _column.min()
        elif normalization == 'zscore':
            _offset, _scale = _column.mean(), _column.std(ddof = 0)
        elif normalization == 'maxabs':
            _offset, _scale = 0, np.abs(_column).max()
        else:
            _offset, _scale = 0, 1
        return np.zeros_like(_column) if _scale == 0 else (_column - _offset) / _scale
    import torch
    _column = torch.tensor(values, dtype = torch.float64, device = 'cpu')
    if normalization == 'minmax':
        _offset, _scale = _column.min(), _column.max() - _column.min()
    elif normalization == 'zscore':
        _offset, _scale = _column.mean(), _column.std(unbiased = False)
    elif normalization == 'maxabs':
        _offset, _scale = 0, _column.abs().max()
    else:
        _offset, _scale = 0, 1
    return torch.zeros_like(_column) if _scale == 0 else (_column - _offset) / _scale


def buildInputTensor(inputs, nKlines, timestamp, dataRaw, dataAggregated, dataCombined = None, usesNumpyInput = False):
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
            _number = _inputNumber(_row, _field if _fieldIndex is None else _fieldIndex)
            if _number is None:
                return None
            _values.append(_number)
        _columns.append(_normalizeColumn(_values, _spec['normalization'], usesNumpyInput = usesNumpyInput))
    if usesNumpyInput:
        _tensor = np.stack(_columns, axis = 1).astype(np.float32)
        return _tensor if np.isfinite(_tensor).all() else None
    import torch
    _tensor = torch.stack(_columns, dim = 1).to(dtype = torch.float32)
    return _tensor if torch.isfinite(_tensor).all().item() else None


class InputTensorCache:
    """Reuse feature windows and normalize only columns whose values changed.

    ``stableRows`` requires immutable rows: an updated row must be replaced with
    a new object. The default also checks rows that callers mutate in place.
    The returned tensor belongs to this cache and is updated by later builds.
    """
    def __init__(self, inputs, nKlines, stableRows = False, usesNumpyInput = False):
        if type(nKlines) is not int or nKlines < 1:
            raise ValueError('nKlines and timestamp must be valid integers')
        validateInputs(inputs, 'combined')
        self.inputs = [dict(_spec) for _spec in inputs]
        self.nKlines = nKlines
        self.stableRows = stableRows
        self.usesNumpyInput = usesNumpyInput
        self._values = [[None] * nKlines for _spec in inputs]
        if usesNumpyInput:
            self._tensor = np.empty((nKlines, len(inputs)), dtype = np.float32)
        else:
            import torch
            self._tensor = torch.empty((nKlines, len(inputs)), dtype = torch.float32, device = 'cpu')
        self._invalid = set(range(len(inputs)))
        self._invalidCells = {_index: set(range(nKlines)) for _index, _spec in enumerate(inputs) if _spec['normalization'] == 'none'}
        self._revision = 0
        self._outputRevision = None
        self._outputModel = None
        self._output = None
        self._intervals = {}
        self._groups = {}
        for _index, _spec in enumerate(self.inputs):
            _source, _target = _spec['source'], _spec['target']
            _interval = None if _source == 'combined' else (0 if _source == 'raw' else _spec['intervalID'])
            _key = (_source, _interval, _target)
            _group = self._groups.setdefault(_key, {'fields': {}, 'columns': [], 'noneColumns': [], 'timestamps': (), 'rows': []})
            _field = _spec['field'] if _source in ('analysis', 'combined') else _fieldIndexes(_target)[_spec['field'].upper()]
            _group['fields'].setdefault(_field, []).append(_index)
            _group['columns'].append(_index)
            if _spec['normalization'] == 'none':
                _group['noneColumns'].append(_index)
        self._missing = object()

    def _resetGroup(self, group):
        if group['timestamps']:
            self._revision += 1
            for _index in group['columns']:
                self._values[_index] = [None] * self.nKlines
                if _index in self._invalidCells:
                    self._invalidCells[_index] = set(range(self.nKlines))
            group['timestamps'], group['rows'] = (), []
        self._invalid.update(group['columns'])

    def build(self, timestamp, dataRaw, dataAggregated, dataCombined = None):
        if type(timestamp) is not int:
            raise ValueError('nKlines and timestamp must be valid integers')
        from common import auxiliaries
        if not self.usesNumpyInput:
            import torch
        _dirty = {}
        for (_source, _interval, _target), _group in self._groups.items():
            if _source == 'raw':
                _history = (dataRaw or {}).get(_target, {})
            elif _source == 'combined':
                _history = (dataCombined or {}).get(_target, {})
            else:
                _container = (dataAggregated or {}).get(_interval, {})
                _history = _container.get(_target, {}) if isinstance(_container, dict) else None
            if not isinstance(_history, dict):
                self._resetGroup(_group)
                continue
            if _source == 'combined':
                _timestamps = tuple(sorted(_ts for _ts in _history if type(_ts) in (int, float) and math.isfinite(_ts))[-self.nKlines:])
            else:
                _current = auxiliaries.getNextIntervalTickTimestamp(intervalID = _interval, timestamp = timestamp, nTicks = 0)
                _cached = self._intervals.get(_interval)
                if _cached is None or _cached[0] != _current:
                    _cached = (_current, tuple(reversed(auxiliaries.getTimestampList_byNTicks(intervalID = _interval, timestamp = _current, nTicks = self.nKlines))))
                    self._intervals[_interval] = _cached
                _timestamps = _cached[1]
            if len(_timestamps) != self.nKlines:
                self._resetGroup(_group)
                continue
            if _timestamps != _group['timestamps']:
                _positions = {_ts: _position for _position, _ts in enumerate(_group['timestamps'])}
                _oldPositions = [_positions.get(_ts) for _ts in _timestamps]
                _newRows = [_position for _position, _oldPosition in enumerate(_oldPositions) if _oldPosition is None]
                _reusedRows = [_position for _position, _oldPosition in enumerate(_oldPositions) if _oldPosition is not None]
                _noneColumns = _group['noneColumns']
                if _reusedRows and _noneColumns:
                    # Advanced indexing copies the source before overlapping shifts.
                    if self.usesNumpyInput:
                        _newIndexes = np.asarray(_reusedRows, dtype = np.intp)[:, None]
                        _oldIndexes = np.asarray([_oldPositions[_position] for _position in _reusedRows], dtype = np.intp)[:, None]
                    else:
                        _newIndexes = torch.tensor(_reusedRows, dtype = torch.long, device = 'cpu').unsqueeze(1)
                        _oldIndexes = torch.tensor([_oldPositions[_position] for _position in _reusedRows], dtype = torch.long, device = 'cpu').unsqueeze(1)
                    self._tensor[_newIndexes, _noneColumns] = self._tensor[_oldIndexes, _noneColumns]
                _group['rows'] = [self._missing if _position is None else _group['rows'][_position] for _position in _oldPositions]
                for _index in _group['columns']:
                    _previous = self._values[_index]
                    self._values[_index] = [None if _position is None else _previous[_position] for _position in _oldPositions]
                    if _index in self._invalidCells:
                        _previousInvalid = self._invalidCells[_index]
                        self._invalidCells[_index] = {_position for _position, _oldPosition in enumerate(_oldPositions) if _oldPosition is None or _oldPosition in _previousInvalid}
                        _dirty[_index] = set(_newRows)
                    else:
                        _dirty[_index] = None
                _group['timestamps'] = _timestamps
            _rows = _group['rows']
            for _position, _ts in enumerate(_timestamps):
                _row = _history.get(_ts)
                if self.stableRows and _row is _rows[_position]:
                    continue
                for _field, _columns in _group['fields'].items():
                    _number = _inputNumber(_row, _field)
                    for _index in _columns:
                        _previous = self._values[_index][_position]
                        if _number != _previous or (_number == 0 and math.copysign(1, _number) != math.copysign(1, _previous)):
                            self._values[_index][_position] = _number
                            if _index in self._invalidCells:
                                _dirty.setdefault(_index, set()).add(_position)
                            else:
                                _dirty[_index] = None
                _rows[_position] = _row
        if _dirty:
            self._revision += 1
        for _index, _positions in _dirty.items():
            _values = self._values[_index]
            if _index in self._invalidCells:
                _invalidCells = self._invalidCells[_index]
                _validPositions = []
                for _position in _positions:
                    if _values[_position] is None:
                        _invalidCells.add(_position)
                    else:
                        _validPositions.append(_position)
                if _validPositions:
                    _column = _normalizeColumn([_values[_position] for _position in _validPositions], 'none', usesNumpyInput = self.usesNumpyInput)
                    _column = _column.astype(np.float32) if self.usesNumpyInput else _column.to(dtype = torch.float32)
                    self._tensor[_validPositions, _index] = _column
                    _finiteValues = np.isfinite(_column).tolist() if self.usesNumpyInput else torch.isfinite(_column).tolist()
                    for _position, _finite in zip(_validPositions, _finiteValues):
                        if _finite:
                            _invalidCells.discard(_position)
                        else:
                            _invalidCells.add(_position)
                if _invalidCells:
                    self._invalid.add(_index)
                else:
                    self._invalid.discard(_index)
                continue
            if any(_value is None for _value in _values):
                self._invalid.add(_index)
                continue
            _column = _normalizeColumn(_values, self.inputs[_index]['normalization'], usesNumpyInput = self.usesNumpyInput)
            _column = _column.astype(np.float32) if self.usesNumpyInput else _column.to(dtype = torch.float32)
            _finite = bool(np.isfinite(_column).all()) if self.usesNumpyInput else torch.isfinite(_column).all().item()
            if not _finite:
                self._invalid.add(_index)
                continue
            self._tensor[:, _index] = _column
            self._invalid.discard(_index)
        return None if self._invalid else self._tensor

    def _evaluate(self, model, tensor):
        # Inference models keep fixed weights; retain only a weak reference and scalar.
        if self._outputModel is not None and self._outputModel() is model and self._outputRevision == self._revision:
            return self._output
        _output = float(model.forward(inputData = tensor)[0]) * 2 - 1
        try:
            self._outputModel = weakref.ref(model)
        except TypeError:
            self._outputModel = None
        self._outputRevision, self._output = self._revision, _output
        return _output


def evaluateNNA(model, timestamp, dataRaw, dataAggregated, dataCombined, alpha, beta, inputCache = None):
    """Evaluate configured features and apply the established NNA score curve."""
    _inputs = model.getInputs()
    if _inputs is None:
        raise ValueError('Configured feature evaluation requires a formatVersion 2 model')
    if type(alpha) not in (float, int) or not 0.01 <= alpha <= 1:
        raise ValueError('Invalid NNA alpha')
    if type(beta) is not int or not 2 <= beta <= 20:
        raise ValueError('Invalid NNA beta')
    if inputCache is None:
        _tensor = buildInputTensor(_inputs, model.getNKlines(), timestamp, dataRaw, dataAggregated, dataCombined, usesNumpyInput = getattr(model, 'usesNumpyInput', False))
    else:
        if inputCache.inputs != _inputs or inputCache.nKlines != model.getNKlines() or inputCache.usesNumpyInput != getattr(model, 'usesNumpyInput', False):
            raise ValueError('Input cache does not match the configured model features')
        _tensor = inputCache.build(timestamp, dataRaw, dataAggregated, dataCombined)
    if _tensor is None:
        _observeNNA(model, 'unavailable', 'unknown')
        return None
    _output = float(model.forward(inputData = _tensor)[0]) * 2 - 1 if inputCache is None else inputCache._evaluate(model, _tensor)
    if not math.isfinite(_output):
        _observeNNA(model, 'ready', 'invalid')
        return None
    _score = abs(round(math.atan(pow(_output / alpha, beta)) * 2 / math.pi, 5))
    _observeNNA(model, 'ready', 'ready')
    return _score if _output >= 0 else -_score
