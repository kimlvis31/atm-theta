"""Read legacy SQLite models and atomically persist standard inference models."""
import json
import hashlib
import os
import re
import sqlite3
import struct
import tempfile
from contextlib import closing
from pathlib import Path

MAX_HEADER_BYTES = 8 * 1024 * 1024


def inferenceModelPath(path_project, neuralNetworkCode):
    if not isinstance(neuralNetworkCode, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', neuralNetworkCode):
        raise ValueError('neuralNetworkCode must contain only ASCII letters, digits, underscores or hyphens')
    if neuralNetworkCode.upper() in {'CON', 'PRN', 'AUX', 'NUL', *('COM' + str(i) for i in range(1, 10)), *('LPT' + str(i) for i in range(1, 10))}:
        raise ValueError('neuralNetworkCode is a reserved filename')
    directory = Path(path_project) / 'sys' / 'data' / 'common' / 'neural-networks'
    path = directory / (neuralNetworkCode + '.safetensors')
    if not directory.resolve().is_relative_to(Path(path_project).resolve()) or path.resolve().parent != directory.resolve() or path.is_symlink():
        raise ValueError('Inference model path escapes its storage directory')
    return path


def _inferenceMetadata(metadata, neuralNetworkCode):
    from common.neural_networks.inference import _validateMetadata
    if not isinstance(metadata, dict):
        raise ValueError('Model metadata must be a dictionary')
    metadata = dict(metadata)
    if metadata.get('neuralNetworkCode', neuralNetworkCode) != neuralNetworkCode:
        raise ValueError('neuralNetworkCode conflicts with model metadata')
    metadata['neuralNetworkCode'] = neuralNetworkCode
    metadata.setdefault('device', 'auto')
    _validateMetadata(metadata)
    try:
        json.dumps(metadata, allow_nan = False)
    except (TypeError, ValueError) as error:
        raise ValueError('Model metadata must be finite JSON data') from error
    return metadata


def _validatedState(metadata, stateDict):
    from common.neural_networks.inference import validateModelState
    validateModelState(metadata, stateDict)
    return stateDict


def _decodeInferenceData(data, neuralNetworkCode):
    from safetensors.torch import load
    try:
        if len(data) < 8:
            raise ValueError('Missing safetensors header')
        headerSize = struct.unpack('<Q', data[:8])[0]
        if headerSize > len(data) - 8:
            raise ValueError('Truncated safetensors header')
        header = json.loads(data[8:8 + headerSize])
        fileMetadata = header.get('__metadata__')
        if not isinstance(fileMetadata, dict) or set(fileMetadata) != {'metadata'}:
            raise ValueError('Expected a single metadata JSON string')
        metadata = json.loads(fileMetadata['metadata'])
        if not isinstance(metadata, dict) or metadata.get('neuralNetworkCode') != neuralNetworkCode:
            raise ValueError('Stored neuralNetworkCode does not match the requested model')
        metadata = _inferenceMetadata(metadata, neuralNetworkCode)
        stateDict = _validatedState(metadata, load(data))
        return {**metadata, 'stateDict': stateDict, 'revision': hashlib.sha256(data).hexdigest()}
    except Exception as error:
        raise ValueError('Invalid inference model ' + neuralNetworkCode + ': ' + str(error)) from error


def saveInferenceModel(path_project, neuralNetworkCode, metadata, model, overwrite = True):
    """Validate and atomically publish one standard safetensors inference file."""
    from safetensors.torch import save
    if type(overwrite) is not bool:
        raise ValueError('overwrite must be a boolean')
    path = inferenceModelPath(path_project, neuralNetworkCode)
    if not overwrite and path.exists():
        raise FileExistsError('The output model already exists')
    metadata = _inferenceMetadata(metadata, neuralNetworkCode)
    for attribute in ('nKlines', 'neuralNetworkType'):
        if hasattr(model, attribute) and getattr(model, attribute) != metadata[attribute]:
            raise ValueError('Model ' + attribute + ' conflicts with metadata')
    if metadata['formatVersion'] == 2:
        if not callable(getattr(model, 'getInputs', None)) or model.getInputs() != metadata['inputs']:
            raise ValueError('Model inputs conflict with metadata')
        if not callable(getattr(model, 'getAnalysisScope', None)) or model.getAnalysisScope() != metadata['analysisScope']:
            raise ValueError('Model analysisScope conflicts with metadata')
        if not callable(getattr(model, 'getMinInterval', None)) or model.getMinInterval() != metadata.get('minInterval', 0 if metadata['analysisScope'] == 'combined' else None):
            raise ValueError('Model minInterval conflicts with metadata')
    elif callable(getattr(model, 'getInputs', None)) and isinstance(model.getInputs(), list):
        raise ValueError('A version 2 model cannot be saved with version 1 metadata')
    # On case-insensitive filesystems, a differently cased code can name an
    # existing file. Never silently replace a different model's identity.
    try:
        existingData = path.read_bytes()
    except FileNotFoundError:
        existingData = None
    if existingData is not None:
        _decodeInferenceData(existingData, neuralNetworkCode)
    stateDict = {name: tensor.detach().cpu().contiguous().clone() for name, tensor in model.state_dict().items()}
    _validatedState(metadata, stateDict)
    data = save(stateDict, metadata = {'metadata': json.dumps(metadata, sort_keys = True, separators = (',', ':'), allow_nan = False)})
    path.parent.mkdir(parents = True, exist_ok = True)
    temporaryPath = None
    try:
        with tempfile.NamedTemporaryFile(mode = 'wb', dir = path.parent, prefix = '.inference-', suffix = '.tmp', delete = False) as output:
            temporaryPath = Path(output.name)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if overwrite:
            os.replace(temporaryPath, path)
        else:
            # A hard link publishes the complete file atomically and cannot
            # replace a checkpoint created after the initial existence check.
            os.link(temporaryPath, path)
    finally:
        if temporaryPath is not None and temporaryPath.exists():
            temporaryPath.unlink()
    return {**metadata, 'stateDict': stateDict, 'revision': hashlib.sha256(data).hexdigest()}


def loadInferenceData(path_project, neuralNetworkCode):
    """Load a complete CPU snapshot; absence is the only None result."""
    path = inferenceModelPath(path_project, neuralNetworkCode)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return _decodeInferenceData(data, neuralNetworkCode)


def modelDatabasePath(path_project):
    return Path(path_project) / 'sys' / 'data' / 'common' / 'neural-networks' / 'atmTheta_neuralNetworks.db'


def legacyModelDatabasePath(path_project):
    return Path(path_project) / 'sys' / 'data' / 'db' / 'atmTheta_neuralNetworks.db'


def quoteIdentifier(value):
    return '"' + value.replace('"', '""') + '"'


def readDescriptions(sqlConn, neuralNetworkCode = None, includeLogs = True):
    """Decode the established SQLite schema without changing weights or tensor addresses."""
    tables = {row[0] for row in sqlConn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if 'neuralNetworkDescriptions' not in tables:
        return {}
    descriptions = {}
    query = 'SELECT * FROM neuralNetworkDescriptions'
    parameters = ()
    if neuralNetworkCode is not None:
        query += ' WHERE neuralNetworkCode = ?'
        parameters = (neuralNetworkCode,)
    for row in sqlConn.execute(query + ' ORDER BY id', parameters):
        connections = []
        if row[8] in tables:
            for connection in sqlConn.execute(f'SELECT * FROM {quoteIdentifier(row[8])} ORDER BY id'):
                connections.append((connection[1], connection[2], json.loads(connection[3]), connection[4]))
        logs = []
        tests = []
        for tableName, target in ((row[9], logs), (row[10], tests)):
            if includeLogs and tableName in tables:
                target.extend(json.loads(log[1]) for log in sqlConn.execute(f'SELECT * FROM {quoteIdentifier(tableName)} ORDER BY id'))
        descriptions[row[1]] = {'neuralNetworkType': row[2], 'nKlines': row[3],
                                'hiddenLayers': json.loads(row[4]), 'outputLayer': json.loads(row[5]),
                                'generationTime': row[6], 'hashedControlKey': row[7],
                                'neuralNetworkConnectionData': connections,
                                'trainingLogs': logs, 'performanceTestLogs': tests}
    return descriptions


def loadModelDescriptions(path_project):
    descriptions = {}
    # Canonical records take precedence; legacy records remain untouched and readable.
    for path in (legacyModelDatabasePath(path_project), modelDatabasePath(path_project)):
        if path.is_file():
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri = True)) as sqlConn:
                descriptions.update(readDescriptions(sqlConn))
                if sqlConn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'modelTombstones'").fetchone():
                    for row in sqlConn.execute('SELECT neuralNetworkCode FROM modelTombstones'):
                        descriptions.pop(row[0], None)
    return descriptions


def loadModelData(path_project, neuralNetworkCode):
    for path in (modelDatabasePath(path_project), legacyModelDatabasePath(path_project)):
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri = True)) as sqlConn:
            if sqlConn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'modelTombstones'").fetchone():
                if sqlConn.execute('SELECT 1 FROM modelTombstones WHERE neuralNetworkCode = ?', (neuralNetworkCode,)).fetchone():
                    return None
            description = readDescriptions(sqlConn, neuralNetworkCode, includeLogs = False).get(neuralNetworkCode)
            if description is not None:
                return {'neuralNetworkCode': neuralNetworkCode,
                        'nKlines': description['nKlines'], 'hiddenLayers': description['hiddenLayers'],
                        'outputLayer': description['outputLayer'],
                        'connections': description['neuralNetworkConnectionData']}
    return None
