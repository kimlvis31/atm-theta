"""Read-only access to persisted neural networks, independent of either core."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path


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
