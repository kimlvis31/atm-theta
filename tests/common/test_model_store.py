import json
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from common.neural_networks import model_store


def populateModel(sqlConn, code = 'MODEL_A'):
    sqlConn.execute('CREATE TABLE neuralNetworkDescriptions (id INTEGER PRIMARY KEY, neuralNetworkCode TEXT, neuralNetworkType TEXT, nKlines INTEGER, hiddenLayers TEXT, outputLayer TEXT, generationTime INTEGER, hashedControlKey BLOB, networkConnectionDataTableName TEXT, trainingLogsTableName TEXT, performanceTestLogsTableName TEXT)')
    sqlConn.execute('CREATE TABLE connections (id INTEGER PRIMARY KEY, type TEXT, layerAddress TEXT, tensorAddress TEXT, value TEXT)')
    sqlConn.execute('CREATE TABLE training (id INTEGER PRIMARY KEY, trainingLog TEXT)')
    sqlConn.execute('CREATE TABLE performance (id INTEGER PRIMARY KEY, performanceTestLog TEXT)')
    sqlConn.execute('INSERT INTO neuralNetworkDescriptions VALUES (0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (code, 'MLP', 2, json.dumps([{'nNodes': 3}]), json.dumps({'nNodes': 1}), 17, b'hashed', 'connections', 'training', 'performance'))
    sqlConn.execute('INSERT INTO connections VALUES (0, ?, ?, ?, ?)', ('WEIGHT', '0', json.dumps([1, 2]), 0.125))
    sqlConn.execute('INSERT INTO training VALUES (0, ?)', (json.dumps({'epoch': 4, 'loss': 0.25}),))
    sqlConn.execute('INSERT INTO performance VALUES (0, ?)', (json.dumps({'loss': 0.5}),))
    sqlConn.commit()


class ModelStoreTests(unittest.TestCase):
    def testEstablishedSchemaAndConnectionTupleShape(self):
        with sqlite3.connect(':memory:') as sqlConn:
            populateModel(sqlConn)
            description = model_store.readDescriptions(sqlConn)['MODEL_A']
            self.assertEqual(description['neuralNetworkConnectionData'], [('WEIGHT', '0', [1, 2], '0.125')])
            self.assertIsInstance(description['neuralNetworkConnectionData'][0], tuple)
            self.assertEqual(description['hashedControlKey'], b'hashed')
            self.assertEqual(description['trainingLogs'], [{'epoch': 4, 'loss': 0.25}])

    def testSelectedModelDoesNotFetchLogsOrOtherWeights(self):
        with sqlite3.connect(':memory:') as sqlConn:
            populateModel(sqlConn)
            queries = []
            sqlConn.set_trace_callback(queries.append)
            description = model_store.readDescriptions(sqlConn, 'MODEL_A', includeLogs = False)['MODEL_A']
            self.assertEqual(description['trainingLogs'], [])
            self.assertTrue(any('WHERE neuralNetworkCode' in query for query in queries))
            self.assertFalse(any('FROM "training"' in query or 'FROM "performance"' in query for query in queries))

    def testMissingModelReturnsNoneWithoutCreatingDatabase(self):
        with mock.patch.object(Path, 'is_file', return_value = False), mock.patch.object(model_store.sqlite3, 'connect') as connect:
            self.assertIsNone(model_store.loadModelData('unused-project', 'MISSING'))
            connect.assert_not_called()

    def testCanonicalReadOnlySelectedQueryClosesConnection(self):
        sqlConn = sqlite3.connect(':memory:')
        populateModel(sqlConn)
        with mock.patch.object(Path, 'is_file', return_value = True), mock.patch.object(model_store.sqlite3, 'connect', return_value = sqlConn) as connect:
            data = model_store.loadModelData('unused-project', 'MODEL_A')
        self.assertEqual(data['connections'], [('WEIGHT', '0', [1, 2], '0.125')])
        self.assertTrue(connect.call_args.args[0].endswith('?mode=ro'))
        self.assertTrue(connect.call_args.kwargs['uri'])
        with self.assertRaises(sqlite3.ProgrammingError):
            sqlConn.execute('SELECT 1')

    def testCanonicalDeletionDoesNotResurrectLegacyModel(self):
        sqlConn = sqlite3.connect(':memory:')
        sqlConn.execute('CREATE TABLE modelTombstones (neuralNetworkCode TEXT PRIMARY KEY)')
        sqlConn.execute('INSERT INTO modelTombstones VALUES (?)', ('MODEL_A',))
        with mock.patch.object(Path, 'is_file', return_value = True), mock.patch.object(model_store.sqlite3, 'connect', return_value = sqlConn) as connect:
            self.assertIsNone(model_store.loadModelData('unused-project', 'MODEL_A'))
        self.assertEqual(connect.call_count, 1)
