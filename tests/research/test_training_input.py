"""Offline training input and deferred requester boundary regression coverage."""
import ast
import copy
import json
import queue
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from research.core.cli import training_input
from research.core.training.training_ipc import TrainingIPC


_PROJECT = Path(__file__).resolve().parents[2]


def example():
    return json.loads((_PROJECT / 'scripts/research/training/example.json').read_text(encoding = 'utf-8'))


def productionClass(relative, name, **dependencies):
    # Execute the original class unchanged, avoiding application startup imports.
    path = _PROJECT / relative
    tree = ast.parse(path.read_text(encoding = 'utf-8'))
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)
    namespace = dict(dependencies, __name__ = 'training_input_test_runtime')
    exec(compile(ast.Module(body = [node], type_ignores = []), str(path), 'exec'), namespace)
    return namespace[name]


class TrainingInputTests(unittest.TestCase):
    def testTrainingPrecisionDefaultsTo32AcceptsExplicit16AndRejectsOtherFormats(self):
        self.assertEqual(training_input.validate(example(),False)['trainingPrecision'],32)
        for value,expected in ((16,16),(32,32),('FP16',16),('32',32)):
            result = training_input.validate(dict(example(),trainingPrecision=value),False)
            self.assertEqual(result['trainingPrecision'],expected)
        for value in (8,64,True,16.,None,'BF16','FP64'):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'^trainingPrecision:'):
                training_input.validate(dict(example(),trainingPrecision=value),False)

    def testExampleHasNoKeyAndNormalizesToCoreArguments(self):
        data = example()
        original = copy.deepcopy(data)
        self.assertNotIn('controlKey', data)
        result = training_input.validate(data, requireControlKey = False)
        self.assertEqual(training_input.validate(result, requireControlKey = False), result)
        self.assertEqual(data, original)
        self.assertEqual(result['targetRange'], (1704067200.0, 1706745600.0))
        self.assertEqual(result['optimizer']['params']['betas'], (0.9, 0.999))
        self.assertEqual(type(result['nEpochs']), int)
        self.assertEqual(type(result['learningRate']), float)
        with self.assertRaisesRegex(ValueError, '^controlKey:'):
            training_input.validate(data)
        data['controlKey'] = 'offline-test-key'
        self.assertEqual(training_input.validate(data)['controlKey'], 'offline-test-key')
        # Core historically accepts keys without a minimum length; authentication
        # remains bcrypt's responsibility, including keys from older models.
        for key in ('', 'short', '한' * 25):
            data['controlKey'] = key
            self.assertEqual(training_input.validate(data)['controlKey'], key)

    def testUTCFormatsAndEpochSecondsNormalizeIdentically(self):
        for target in ([1704067200, 1706745600],
                       ['2024-01-01T00:00:00Z', '2024-02-01T00:00:00+00:00']):
            data = example()
            data['targetRange'] = target
            self.assertEqual(training_input.validate(data, False)['targetRange'],
                             (1704067200.0, 1706745600.0))

    def testInvalidFieldsGiveFieldErrorsWithoutEchoingValues(self):
        cases = [('neuralNetworkCode', '', 'neuralNetworkCode'),
                 ('controlKey', 123, 'controlKey'),
                 ('controlKey', '\ud800', 'controlKey'),
                 ('targetCurrencySymbol', None, 'targetCurrencySymbol'),
                 ('targetRange', [2, 1], 'targetRange'),
                 ('targetRange', [True, 2], 'targetRange.start'),
                 ('targetRange', ['2024-01-01T00:00:00+09:00', 2], 'targetRange.start'),
                 ('targetRange', [float('nan'), 2], 'targetRange.start'),
                 ('nEpochs', True, 'nEpochs'), ('nEpochs', 0, 'nEpochs'),
                 ('batchSize', 1.0, 'batchSize'), ('batchSize', '64', 'batchSize'),
                 ('learningRate', 1e-6, 'learningRate'),
                 ('learningRate', float('inf'), 'learningRate'),
                 ('learningRate', 1.1, 'learningRate'),
                 ('swingRange', 0.0009, 'swingRange'), ('swingRange', 0.051, 'swingRange'),
                 ('optimizer', {'type': 'private-invalid-type', 'params': {}}, 'optimizer.type'),
                 ('optimizer', {'type': 'Adam', 'params': {'private-unknown-key': 1}}, 'optimizer.params'),
                 ('optimizer', {'type': 'Adam', 'params': {'betas': [0.9, 1]}}, 'optimizer.params.betas'),
                 ('optimizer', {'type': 'SGD', 'params': {'nesterov': True}}, 'optimizer.params.nesterov'),
                 ('lossFunction', {'type': 'MSE', 'params': {'reduction': 'none'}}, 'lossFunction.params.reduction')]
        for field, value, error in cases:
            with self.subTest(field = field, expected = error):
                data = example()
                data[field] = value
                with self.assertRaises(ValueError) as caught:
                    training_input.validate(data, False)
                self.assertTrue(str(caught.exception).startswith(error + ':'))
                self.assertNotIn('secret', str(caught.exception))
                self.assertNotIn('private-', str(caught.exception))

    def testMissingAndUnknownFieldsAreRejected(self):
        for field in example():
            data = example()
            del data[field]
            with self.subTest(missing = field), self.assertRaisesRegex(ValueError, '^' + field + ':'):
                training_input.validate(data, False)
        data = example()
        data['private-secret-field'] = 'private-secret-value'
        with self.assertRaisesRegex(ValueError, '^training: contains unsupported fields$'):
            training_input.validate(data, False)

    def testAllAdvertisedOptimizersAndLossesAcceptTheirDefaults(self):
        for kind in ('SGD', 'Adam', 'RMSprop', 'Adagrad', 'AdamW'):
            for loss in ('MSE', 'MAE', 'BCE'):
                with self.subTest(optimizer = kind, loss = loss):
                    data = example()
                    data['optimizer'] = {'type': kind, 'params': None}
                    data['lossFunction'] = {'type': loss, 'params': {}}
                    result = training_input.validate(data, False)
                    self.assertEqual(result['optimizer'], {'type': kind, 'params': {}})
        data['optimizer'] = {'type': 'RMSprop', 'params': {'momentum_decay': 0}}
        with self.assertRaisesRegex(ValueError, '^optimizer.params:'):
            training_input.validate(data, False)

    def testTrainingDeviceSupportsInferenceConventionsWithoutHardwareProbing(self):
        for device in ('auto', 'cpu', 'cuda', 'cuda:0'):
            data = dict(example(), outputNeuralNetworkCode = 'OUTPUT', trainingDevice = device)
            result = training_input.validate(data)
            self.assertEqual(result['trainingDevice'], device)
            self.assertEqual(training_input.validate(result), result)
        for device in ('gpu', 'mps', 'cuda:1', None, 1, ['cpu']):
            data = dict(example(), outputNeuralNetworkCode = 'OUTPUT', trainingDevice = device)
            with self.subTest(device = device), self.assertRaisesRegex(ValueError, '^trainingDevice:'):
                training_input.validate(data)
        with self.assertRaisesRegex(ValueError, '^trainingDevice: requires outputNeuralNetworkCode'):
            training_input.validate(dict(example(), trainingDevice = 'cpu'), False)
        self.assertNotIn('trainingDevice', training_input.validate(example(), False))


class TrainingPromptTests(unittest.IsolatedAsyncioTestCase):
    async def testPromptsOneFieldAtATimeWithoutControlKey(self):
        answers = iter(['BTCUSDT_MLP', 'BTCUSDT', '2024/01/01 00:00', '2024/02/01 00:00',
                        'Adam', '', '', '', '', '', 'MSE', '', '10', '64', '0.001', '0.01', ''])
        labels = []

        async def ask(label):
            labels.append(label)
            return next(answers)

        data = await training_input.prompt(ask)
        self.assertEqual(len(labels), 17)
        self.assertTrue(all(label.endswith(': ') for label in labels))
        self.assertTrue(all('control' not in label.lower() for label in labels))
        self.assertNotIn('controlKey', data)
        self.assertEqual(type(data['nEpochs']), int)
        self.assertEqual(type(data['learningRate']), float)
        self.assertEqual(training_input.validate(data, False)['batchSize'], 64)
        self.assertEqual(data['trainingPrecision'],32)


class TrainingRequesterTests(unittest.TestCase):
    def setUp(self):
        self.ipc = mock.Mock()
        # Use the production identity check, with the configured Research GUI peer.
        assistantClass = productionClass('src/common/comm/ipc.py', 'IPCAssistant', _THREADTYPE_MT = 0)
        assistant = assistantClass.__new__(assistantClass)
        assistant._IPCAssistant__settings = types.SimpleNamespace(peers = {'research-gui': object()})
        self.ipc.requesterMatches.side_effect = assistant.requesterMatches
        self.bcrypt = mock.Mock()
        self.bcrypt.checkpw.return_value = True
        jobsClass = productionClass('src/research/core/training/research_jobs.py', 'ResearchJobs',
                                    bcrypt = self.bcrypt, time = time)
        self.jobs = jobsClass.__new__(jobsClass)
        self.jobs.ipcA = self.ipc
        self.jobs._ResearchJobs__neuralNetworks = {'BTCUSDT_MLP': {'status': 'STANDBY',
                                                                 'hashedControlKey': b'hash',
                                                                 'trainingLogs': []}}
        self.jobs._ResearchJobs__currencies = {'BTCUSDT': {'klines_availableRanges': [(1704067200, 1706745600)]}}
        self.jobs._ResearchJobs__neuralNetwork_processes = {}
        self.jobs._ResearchJobs__neuralNetwork_processQueues = []
        data = example()
        data['controlKey'] = 'offline-test-key'
        self.params = training_input.validate(data)

    def testOnlyExactLocalMainAndLegacyResearchGUIReachExistingChecks(self):
        handler = self.jobs._ResearchJobs__far_runTraining
        for requester in ('research-core/MAIN', 'live-core/MAIN', 'research-gui/MAIN',
                          'live-gui/GUI', 'UNKNOWN', None):
            with self.subTest(requester = requester):
                self.assertIsNone(handler(requester, 1, **self.params))
        self.bcrypt.checkpw.assert_not_called()
        for requester in ('MAIN', 'GUI', 'research-gui/GUI'):
            result = handler(requester, 1, **self.params)
            self.assertTrue(result['result'])
            self.assertEqual(result['responseOn'], 'RUNTRAININGREQUEST')
        self.assertEqual(len(self.jobs._ResearchJobs__neuralNetwork_processQueues), 3)
        for process in self.jobs._ResearchJobs__neuralNetwork_processes.values():
            self.assertNotIn('controlKey', process)
            self.assertEqual(process['optimizer'], self.params['optimizer'])
        self.assertEqual(self.jobs._ResearchJobs__neuralNetworks['BTCUSDT_MLP']['trainingLogs'], [])

    def testControlKeyExistingModelAndAvailableRangeChecksRemainInForce(self):
        handler = self.jobs._ResearchJobs__far_runTraining
        self.bcrypt.checkpw.return_value = False
        self.assertFalse(handler('MAIN', 1, **self.params)['result'])
        self.bcrypt.checkpw.assert_called_once_with(b'offline-test-key', b'hash')
        self.bcrypt.checkpw.return_value = True
        outside = dict(self.params, targetRange = (1704067199, 1706745600))
        self.assertFalse(handler('MAIN', 2, **outside)['result'])
        unknown = dict(self.params, neuralNetworkCode = 'missing')
        self.assertFalse(handler('MAIN', 3, **unknown)['result'])
        self.assertEqual(self.jobs._ResearchJobs__neuralNetwork_processQueues, [])

    def testExplicitPrecisionReachesLegacyQueueAndUnsupportedDeviceNeverQueues(self):
        validate = mock.Mock(side_effect=RuntimeError('trainingPrecision=16 is unsupported on this device'))
        self.jobs._ResearchJobs__neuralNetworks['BTCUSDT_MLP']['instance'] = types.SimpleNamespace(validateTrainingPrecision=validate)
        handler = self.jobs._ResearchJobs__far_runTraining
        settings = dict(self.params,trainingPrecision=16)
        result = handler('MAIN',1,**settings)
        self.assertFalse(result['result'])
        self.assertIn('trainingPrecision=16',result['message'])
        self.assertEqual(self.jobs._ResearchJobs__neuralNetwork_processQueues,[])
        validate.side_effect = None
        self.assertTrue(handler('MAIN',2,**settings)['result'])
        process = next(iter(self.jobs._ResearchJobs__neuralNetwork_processes.values()))
        self.assertEqual(process['trainingPrecision'],16)
        validate.assert_called_with(16)

    def testDeferredHandlerAcceptsMainOnlyAfterOwnerExecutesIt(self):
        commands = queue.Queue()
        trainingIPC = TrainingIPC(self.ipc, commands)
        trainingIPC.addFARHandler('runTraining', self.jobs._ResearchJobs__far_runTraining,
                                 immediateResponse = True)
        registration = self.ipc.addFARHandler.call_args
        self.assertFalse(registration.kwargs['immediateResponse'])
        enqueue = registration.args[1]
        enqueue('MAIN', 42, **self.params)
        self.bcrypt.checkpw.assert_not_called()
        self.ipc.sendFARR.assert_not_called()
        callback, arguments = commands.get_nowait()
        callback(**arguments)
        response = self.ipc.sendFARR.call_args.kwargs
        self.assertEqual(response['targetProcess'], 'MAIN')
        self.assertEqual(response['requestID'], 42)
        self.assertTrue(response['functionResult']['result'])


if __name__ == '__main__':
    unittest.main()
