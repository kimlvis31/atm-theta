"""Cached, metadata-only Research views of standard safetensors checkpoints."""
from copy import deepcopy
import json
import re
import struct
import time

from common.neural_networks.model_store import inferenceModelPath, _inferenceMetadata, MAX_HEADER_BYTES
from research.core.cli.result_view import scalarFields, TRAINING_FIELDS


_MAX_HEADER_BYTES = MAX_HEADER_BYTES


class StoredTrainingModels:
    def __init__(self, path_project):
        self.path_project = path_project
        self._cache = {}
        self._lastScan = None
        self._models = {}
        self._errors = {}

    def snapshot(self, protectedCodes = ()):
        now = time.monotonic()
        if self._lastScan is None or now - self._lastScan >= 1:
            self._scan()
            self._lastScan = now
        protected = {code.casefold() for code in protectedCodes}
        models = {code: model for code, model in self._models.items() if code.casefold() not in protected}
        errors = dict(self._errors)
        for code in self._models:
            if code.casefold() in protected:
                errors[code] = 'Checkpoint code conflicts with a protected DB model'
        return deepcopy(models), errors

    def _scan(self):
        models, errors, cache, seen = {}, {}, {}, set()
        try:
            directory = inferenceModelPath(self.path_project, 'RESEARCH_SCAN').parent
            paths = sorted(directory.glob('*.safetensors'))
        except (ValueError, OSError):
            self._models, self._errors = {}, {'storage': 'Checkpoint storage is not accessible'}
            return
        for candidate in paths:
            code = candidate.stem
            if not re.fullmatch(r'[A-Za-z0-9_-]+', code):
                errors['invalidNames'] = 'Checkpoint filenames contain invalid model codes'
                continue
            try:
                path = inferenceModelPath(self.path_project, code)
                if code.casefold() in seen:
                    raise ValueError('Duplicate checkpoint code')
                seen.add(code.casefold())
                stat = path.stat()
                signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                previous = self._cache.get(code)
                if previous is not None and previous[0] == signature:
                    view, error = previous[1:]
                else:
                    try:
                        view, error = self._read(path, code, stat.st_size), None
                    except (ValueError, OSError, TypeError, OverflowError, RecursionError):
                        view, error = None, 'Checkpoint metadata is invalid or unreadable; weights were not loaded'
                cache[code] = (signature, view, error)
                if error is not None:
                    errors[code] = error
                else:
                    models[code] = view
            except (ValueError, OSError):
                errors[code] = 'Checkpoint path is invalid, duplicated or inaccessible'
                for existing in tuple(models):
                    if existing.casefold() == code.casefold():
                        del models[existing]
        self._models, self._errors, self._cache = models, errors, cache

    def _read(self, path, code, size):
        with path.open('rb') as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError('Missing header')
            headerSize = struct.unpack('<Q', prefix)[0]
            if headerSize < 2 or headerSize > _MAX_HEADER_BYTES or headerSize > size - 8:
                raise ValueError('Invalid header size')
            headerBytes = source.read(headerSize)
            if len(headerBytes) != headerSize:
                raise ValueError('Truncated header')
        header = json.loads(headerBytes)
        if not isinstance(header, dict):
            raise ValueError('Invalid header')
        fileMetadata = header.get('__metadata__')
        if not isinstance(fileMetadata, dict) or set(fileMetadata) != {'metadata'}:
            raise ValueError('Invalid metadata envelope')
        metadata = json.loads(fileMetadata['metadata'])
        if not isinstance(metadata, dict) or metadata.get('neuralNetworkCode') != code:
            raise ValueError('Checkpoint identity mismatch')
        metadata = _inferenceMetadata(metadata, code)
        logs = metadata.get('trainingLogs', [])
        if not isinstance(logs, list):
            raise ValueError('Invalid training logs')
        view = {'safetensors': True, 'type': metadata['neuralNetworkType'], 'nKlines': metadata['nKlines'],
                'formatVersion': metadata['formatVersion'], 'status': 'STORED', 'headerStatus': 'VALID',
                'weightsValidated': False, 'trainingLogs': [scalarFields(log, TRAINING_FIELDS) for log in logs],
                'performanceTestLogs': [], 'completion': None, 'completion_ETC_s': None}
        if metadata['formatVersion'] == 2:
            view['analysisScope'] = metadata['analysisScope']
        sourceCode = metadata.get('trainingSource', {}).get('neuralNetworkCode') if isinstance(metadata.get('trainingSource'), dict) else None
        if isinstance(sourceCode, str) and re.fullmatch(r'[A-Za-z0-9_-]+', sourceCode):
            view['sourceNeuralNetworkCode'] = sourceCode
        return view
