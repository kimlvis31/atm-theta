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
    def testCombinedMinimumIntervalRoundTripAndLegacyVersionTwoDefault(self):
        from safetensors.torch import save
        from common.neural_networks.inference import createModel, createInferenceModel
        metadata = {'formatVersion': 2, 'neuralNetworkType': 'MLP', 'nKlines': 1, 'hiddenSize': 3,
                    'neuralNetworkCode': 'COMBINED', 'analysisScope': 'combined', 'minInterval': 2.5,
                    'inputs': [{'source': 'combined', 'target': 'TREND_0', 'field': 'VALUE', 'normalization': 'none'}]}
        model = createModel(metadata)
        loaded = model_store._decodeInferenceData(save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)}), 'COMBINED')
        self.assertEqual(createInferenceModel(loaded, device = 'cpu').getMinInterval(), 2.5)
        with mock.patch.object(Path, 'read_bytes') as read:
            with self.assertRaisesRegex(ValueError, 'minInterval conflicts'):
                model_store.saveInferenceModel('unused-project', 'COMBINED', {**metadata, 'minInterval': 3}, model)
            read.assert_not_called()
        oldMetadata = {key: value for key, value in metadata.items() if key != 'minInterval'}
        old = model_store._decodeInferenceData(save(model.state_dict(), metadata = {'metadata': json.dumps(oldMetadata)}), 'COMBINED')
        self.assertEqual(createInferenceModel(old, device = 'cpu').getMinInterval(), 0)
        for value in (None, True, -1, float('inf'), float('nan'), '5'):
            with self.subTest(minInterval = value), self.assertRaises(ValueError):
                createModel({**metadata, 'minInterval': value})

    def testVersionTwoSixInputsCannotBeSavedAsVersionOne(self):
        from common.neural_networks.inference import createModel
        inputs = [{'source': 'raw', 'target': 'kline', 'field': field, 'normalization': 'none'}
                  for field in ('openPrice', 'highPrice', 'lowPrice', 'closePrice', 'volBase', 'volBaseTakerBuy')]
        metadata = {'formatVersion': 2, 'neuralNetworkType': 'MLP', 'nKlines': 2,
                    'hiddenSize': 3, 'inputs': inputs, 'analysisScope': 'combined'}
        model = createModel(metadata)
        legacyMetadata = {key: value for key, value in metadata.items() if key not in ('inputs', 'analysisScope')}
        legacyMetadata['formatVersion'] = 1
        with mock.patch.object(Path, 'read_bytes') as read:
            with self.assertRaisesRegex(ValueError, 'version 2 model'):
                model_store.saveInferenceModel('unused-project', 'MODEL_V2', legacyMetadata, model)
            read.assert_not_called()

    def testVersionTwoPreservesOrderedInputsAndRejectsDifferentModelInputs(self):
        from safetensors.torch import save
        from common.neural_networks.inference import createModel
        inputs = [{'source': 'raw', 'target': 'kline', 'field': 'closePrice', 'normalization': 'minmax'},
                  {'source': 'raw', 'target': 'kline', 'field': 'volBase', 'normalization': 'maxabs'}]
        metadata = {'formatVersion': 2, 'neuralNetworkType': 'MLP', 'nKlines': 2,
                    'hiddenSize': 3, 'neuralNetworkCode': 'MODEL_V2', 'inputs': inputs, 'analysisScope': 'interval'}
        model = createModel(metadata)
        data = save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)})
        self.assertEqual(model_store._decodeInferenceData(data, 'MODEL_V2')['inputs'], inputs)
        self.assertEqual(model_store._decodeInferenceData(data, 'MODEL_V2')['analysisScope'], 'interval')
        with mock.patch.object(Path, 'read_bytes') as read:
            with self.assertRaisesRegex(ValueError, 'analysisScope conflicts'):
                model_store.saveInferenceModel('unused-project', 'MODEL_V2', {**metadata, 'analysisScope': 'combined'}, model)
            read.assert_not_called()
        for scope in (None, '', 'other'):
            invalid = {**metadata, 'analysisScope': scope}
            if scope is None:
                invalid.pop('analysisScope')
            with self.subTest(analysisScope = scope), self.assertRaisesRegex(ValueError, 'analysisScope'):
                model_store._decodeInferenceData(save(model.state_dict(), metadata = {'metadata': json.dumps(invalid)}), 'MODEL_V2')
        for changedInputs in (list(reversed(inputs)), [inputs[0], {**inputs[1], 'normalization': 'none'}]):
            with self.subTest(inputs = changedInputs), mock.patch.object(Path, 'read_bytes') as read:
                with self.assertRaisesRegex(ValueError, 'inputs conflict'):
                    model_store.saveInferenceModel('unused-project', 'MODEL_V2', {**metadata, 'inputs': changedInputs}, model)
                read.assert_not_called()
        with mock.patch.object(Path, 'read_bytes') as read:
            with self.assertRaisesRegex(ValueError, 'inputs conflict'):
                model_store.saveInferenceModel('unused-project', 'MODEL_V2', metadata, object())
            read.assert_not_called()

    def testSaveRejectsModelMetadataMismatchBeforeWriting(self):
        from common.neural_networks.inference import createModel
        for networkType in ('MLP', 'CNN', 'RNN'):
            metadata = {'formatVersion': 1, 'neuralNetworkType': networkType,
                        'nKlines': 2, 'hiddenSize': 3}
            model = createModel(metadata)
            for field, value in (('nKlines', 3), ('neuralNetworkType', 'RNN' if networkType != 'RNN' else 'CNN')):
                with self.subTest(networkType = networkType, field = field):
                    with mock.patch.object(Path, 'read_bytes') as read, mock.patch.object(Path, 'mkdir') as mkdir:
                        with self.assertRaisesRegex(ValueError, field + ' conflicts'):
                            model_store.saveInferenceModel('unused-project', 'MODEL_A', {**metadata, field: value}, model)
                        read.assert_not_called()
                        mkdir.assert_not_called()

    def testInferencePathRejectsInvalidCodes(self):
        for code in ('', '../MODEL', 'a/b', 'a\\b', 'a:b', 'CON', 'NUL', 'model.safetensors'):
            with self.subTest(code = code), self.assertRaises(ValueError):
                model_store.inferenceModelPath('unused-project', code)

    def testMissingInferenceFileDoesNotCreateAnything(self):
        with mock.patch.object(Path, 'read_bytes', side_effect = FileNotFoundError), mock.patch.object(Path, 'mkdir') as mkdir:
            self.assertIsNone(model_store.loadInferenceData('unused-project', 'MISSING'))
            mkdir.assert_not_called()

    def testInferenceBytesRoundTripAndRevision(self):
        import torch
        from safetensors.torch import save
        from common.neural_networks.inference import createModel
        metadata = {'formatVersion': 1, 'neuralNetworkType': 'MLP', 'nKlines': 2,
                    'hiddenSize': 3, 'neuralNetworkCode': 'MODEL_A'}
        model = createModel(metadata)
        def encode():
            return save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)})
        encoded = encode()
        data = model_store._decodeInferenceData(encoded, 'MODEL_A')
        self.assertEqual(data['device'], 'auto')
        self.assertEqual(data['revision'], model_store._decodeInferenceData(encoded, 'MODEL_A')['revision'])
        for name, tensor in model.state_dict().items():
            self.assertEqual(data['stateDict'][name].device.type, 'cpu')
            self.assertTrue(torch.equal(tensor, data['stateDict'][name]))
        with torch.no_grad():
            model.output.bias.add_(1)
        self.assertNotEqual(data['revision'], model_store._decodeInferenceData(encode(), 'MODEL_A')['revision'])
        with self.assertRaisesRegex(ValueError, 'neuralNetworkCode'):
            model_store._decodeInferenceData(encoded, 'MODEL_B')

    def testInferenceRejectsBrokenBytesAndInvalidMetadata(self):
        from safetensors.torch import save
        from common.neural_networks.inference import createModel
        metadata = {'formatVersion': 1, 'neuralNetworkType': 'MLP', 'nKlines': 2,
                    'hiddenSize': 3, 'neuralNetworkCode': 'MODEL_A'}
        state = createModel(metadata).state_dict()
        for data in (b'', b'broken', save(state)):
            with self.subTest(dataLength = len(data)), self.assertRaises(ValueError):
                model_store._decodeInferenceData(data, 'MODEL_A')
        for field, value in (('formatVersion', 2), ('nKlines', True), ('hiddenSize', 0), ('device', 'other')):
            invalid = {**metadata, field: value}
            with self.subTest(field = field), self.assertRaises(ValueError):
                model_store._decodeInferenceData(save(state, metadata = {'metadata': json.dumps(invalid)}), 'MODEL_A')
        state.pop('output.bias')
        with self.assertRaisesRegex(ValueError, 'stateDict'):
            model_store._decodeInferenceData(save(state, metadata = {'metadata': json.dumps(metadata)}), 'MODEL_A')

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
