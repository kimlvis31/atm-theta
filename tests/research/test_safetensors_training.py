"""CPU/CUDA training and atomic checkpoint boundaries with in-memory storage."""
import ast
import io
import json
import queue
import time
import traceback
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy
import torch
from safetensors.torch import save

from common.neural_networks import inference, model_store
from common import auxiliaries
from research.core.cli import training_input
from research.core.cli.commands import ResearchCommands
from research.core.training import safetensors_training
from research.core.training import stored_models
from test_training_input import example, productionClass


def modelData(kind = 'MLP', version = 2, trainingLogs = None):
    metadata = {'formatVersion': version, 'neuralNetworkCode': 'SOURCE', 'neuralNetworkType': kind,
                'nKlines': 2, 'hiddenSize': 3, 'device': 'cpu'}
    if version == 2:
        metadata.update(analysisScope = 'interval', inputs = [
            {'source': 'raw', 'target': 'kline', 'field': 'closePrice', 'normalization': 'minmax'},
            {'source': 'raw', 'target': 'kline', 'field': 'volBase', 'normalization': 'maxabs'}])
    if trainingLogs is not None:
        metadata['trainingLogs'] = trainingLogs
    model = inference.createModel(metadata)
    return model_store._decodeInferenceData(save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)}), 'SOURCE')


def trainerFor(data, output = 'OUTPUT', device = 'cpu', trainingPrecision = 32):
    with mock.patch.object(safetensors_training, 'loadInferenceData', return_value = data), \
         mock.patch.object(Path, 'exists', return_value = False):
        return safetensors_training.SafetensorsTrainer('memory-project', 'SOURCE', output, device = device,trainingPrecision=trainingPrecision)


def jobsFor():
    path = Path(__file__).resolve().parents[2] / 'src/research/core/training/research_jobs.py'
    namespace = dict(time = time, torch = torch, numpy = numpy, _NUMPYDTYPE = numpy.float64,
                     auxiliaries = auxiliaries, KLINTERVAL = 0, traceback = traceback,
                     termcolor = types.SimpleNamespace(colored = lambda text, *args: text))
    tree = ast.parse(path.read_text(encoding = 'utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
                (target.id.startswith('_PROCESS_') or target.id.startswith('KLINDEX_')) for target in node.targets):
            exec(compile(ast.Module(body = [node], type_ignores = []), str(path), 'exec'), namespace)
    cls = productionClass('src/research/core/training/research_jobs.py', 'ResearchJobs', **namespace)
    jobs = cls.__new__(cls)
    jobs.path_project = 'memory-project'
    jobs.ipcA = mock.Mock()
    jobs._ResearchJobs__neuralNetworks = {}
    jobs._ResearchJobs__neuralNetwork_processes = {}
    jobs._ResearchJobs__neuralNetwork_processQueues = []
    jobs._ResearchJobs__neuralNetwork_currentProcessCode = None
    jobs._ResearchJobs__currencies = {'BTCUSDT': {'klines_availableRanges': [(0, 2000000000)]}}
    return jobs


class SafetensorsTrainingTests(unittest.TestCase):
    def testResearchLegacyFP32AdapterPreservesOriginalWeightsBatchesAndEvaluation(self):
        from common.neural_networks.neural_networks import neuralNetwork_MLP
        from research.core.training.legacy_training import ResearchMLP
        options = dict(nKlines=2,hiddenLayers=[dict(size=3,type='RELU',params={})],
                       outputLayer=dict(type='SIGMOID',params={}),device='cpu')
        original,selected = neuralNetwork_MLP(**options),ResearchMLP(**options)
        selected._neuralNetwork_MLP__nnModel.load_state_dict(original._neuralNetwork_MLP__nnModel.state_dict())
        rows = numpy.arange(39,dtype=numpy.float32).reshape(3,13)/100
        rows[:,0] = (0,1,0)
        selected.setTrainingPrecision(32)
        for model in (original,selected):
            model.setOptimizer(.01,dict(type='Adam',params={}))
            model.setLossFunction(dict(type='BCE',params={}))
            model.loadDataSet(rows,batch_size=2,shuffle=False)
            model.setTrainMode()
            model.trainOnBatch()
            model.trainOnBatch()
            model.setEvaluationMode()
        self.assertEqual(selected.evaluateBatch(),original.evaluateBatch())
        for actual,expected in zip(selected._neuralNetwork_MLP__nnModel.parameters(),original._neuralNetwork_MLP__nnModel.parameters()):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def testMixedPrecisionProtectsOutputLossMasterOptimizerAndSavedWeights(self):
        supported = 0
        for device in ('cpu',)+(('cuda',) if torch.cuda.is_available() else ()):
            for kind in ('MLP','CNN','RNN'):
                with self.subTest(device=device,kind=kind):
                    data = modelData(kind)
                    source = {name:value.clone() for name,value in data['stateDict'].items()}
                    try:
                        trainer = trainerFor(data,device=device,trainingPrecision=16)
                    except RuntimeError as error:
                        self.assertIn('trainingPrecision=16',str(error))
                        print('TRAINING_FP16_UNAVAILABLE',device,kind,str(error),flush=True)
                        continue
                    supported += 1
                    try:
                        trainer.setOptimizer(.01,dict(type='Adam',params={}))
                        trainer.setLossFunction(dict(type='BCE',params={}))
                        rows = torch.tensor([[0.,.1,.2,.3,.4],[1.,.4,.3,.2,.1],[1.,.2,.3,.4,.5]])
                        trainer.loadDataSet(rows,2,shuffle=False)
                        inputs,_ = trainer._batch()
                        output = trainer._training_precision.forward(trainer.model,inputs)
                        self.assertEqual(output.dtype,torch.float32)
                        self.assertTrue(trainer._training_precision.scaler.is_enabled())
                        trainer.resetIterator()
                        for _ in range(3):trainer.trainOnBatch()
                        self.assertTrue(any(not torch.equal(source[name],value.cpu()) for name,value in trainer.model.state_dict().items()))
                        self.assertTrue(all(value.dtype==torch.float32 for value in trainer.model.parameters()))
                        for state in trainer._optimizer.state.values():
                            self.assertEqual(state['exp_avg'].dtype,torch.float32)
                            self.assertEqual(state['exp_avg_sq'].dtype,torch.float32)
                        trainer.setEvaluationMode()
                        self.assertTrue(numpy.isfinite(trainer.evaluateBatch()))
                        def saveMemory(project,code,metadata,model,overwrite):
                            return model_store._decodeInferenceData(save(model.state_dict(),metadata={'metadata':json.dumps(metadata)}),code)
                        with mock.patch.object(safetensors_training,'saveInferenceModel',side_effect=saveMemory):
                            saved = trainer.save(dict(lossAverage=.25))
                        self.assertTrue(all(value.dtype==torch.float32 for value in saved['stateDict'].values()))
                        self.assertEqual(saved['trainingPrecision'],16)
                        self.assertTrue(all(torch.equal(source[name],value) for name,value in data['stateDict'].items()))
                    finally:
                        trainer.close()
        if not supported:self.skipTest('Available devices explicitly rejected FP16 training; no fallback was used')

    def testResearchLegacyFP16PreservesBatchCycleAndFP32ConnectionStorage(self):
        from research.core.training.legacy_training import ResearchMLP
        model = ResearchMLP(nKlines=2,hiddenLayers=[dict(size=3,type='RELU',params={})],
                            outputLayer=dict(type='SIGMOID',params={}),device='cpu')
        try:model.setTrainingPrecision(16)
        except RuntimeError as error:self.skipTest(str(error))
        model.setOptimizer(.01,dict(type='Adam',params={}))
        model.setLossFunction(dict(type='BCE',params={}))
        rows = numpy.arange(39,dtype=numpy.float32).reshape(3,13)/100
        rows[:,0] = (0,1,0)
        self.assertEqual(model.loadDataSet(rows,2,shuffle=False),2)
        before = [value.clone() for value in model._neuralNetwork_MLP__nnModel.parameters()]
        for _ in range(3):model.trainOnBatch()
        self.assertEqual(model._neuralNetwork_MLP__dataSet_batchIndex,1)
        self.assertTrue(any(not torch.equal(actual,expected) for actual,expected in zip(model._neuralNetwork_MLP__nnModel.parameters(),before)))
        self.assertTrue(all(value.dtype==torch.float32 for value in model._neuralNetwork_MLP__nnModel.parameters()))
        model.setEvaluationMode()
        self.assertTrue(numpy.isfinite(model.evaluateBatch()))
        connections = model.getConnections()
        model.importConnectionsData(connections)
        model.setTrainingPrecision(32)
        self.assertEqual(model.trainingPrecision,32)

    def testMixedPrecisionOverflowSkipsUpdateAndBacksOffScale(self):
        from research.core.training.precision import TrainingPrecision
        try:policy = TrainingPrecision(16,'cpu')
        except RuntimeError as error:self.skipTest(str(error))
        model = torch.nn.Sequential(torch.nn.Linear(1,1,bias=False),torch.nn.ReLU(),torch.nn.Linear(1,1,bias=False))
        with torch.no_grad():
            for parameter in model.parameters():parameter.fill_(1.)
        optimizer = torch.optim.SGD(model.parameters(),lr=.1)
        before = [value.clone() for value in model.parameters()]
        scale = policy.scaler.get_scale()
        output = policy.forward(model,torch.full((1,1),10000.))
        loss = output.square().mean()
        self.assertTrue(torch.isfinite(loss).item())
        policy.step(loss,optimizer)
        self.assertLess(policy.scaler.get_scale(),scale)
        for actual,expected in zip(model.parameters(),before):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        optimizer.zero_grad(set_to_none=True)
        policy.step(policy.forward(model,torch.full((1,1),.01)).square().mean(),optimizer)
        self.assertTrue(any(not torch.equal(actual,expected) for actual,expected in zip(model.parameters(),before)))

    def testUnsupportedAMPFailsExplicitlyAndInvalidPrecisionNeverLoadsSource(self):
        from research.core.training.precision import TrainingPrecision
        with mock.patch.object(torch.amp.autocast_mode,'is_autocast_available',return_value=False), \
             self.assertRaisesRegex(RuntimeError,'trainingPrecision=16 is unsupported'):
            TrainingPrecision(16,'cpu')
        with mock.patch.object(safetensors_training,'loadInferenceData') as load, \
             self.assertRaisesRegex(ValueError,'trainingPrecision'):
            safetensors_training.SafetensorsTrainer('memory-project','SOURCE','OUTPUT',trainingPrecision=64)
        load.assert_not_called()

    def testAllArchitecturesTrainAndPersistCompleteInferenceStateWithoutChangingSource(self):
        for kind in ('MLP', 'CNN', 'RNN'):
            with self.subTest(kind = kind):
                data = modelData(kind)
                source = {name: tensor.clone() for name, tensor in data['stateDict'].items()}
                trainer = trainerFor(data)
                trainer.setOptimizer(0.01, {'type': 'Adam', 'params': {}})
                trainer.setLossFunction({'type': 'BCE', 'params': {}})
                rows = torch.tensor([[0., .1, .2, .3, .4], [1., .4, .3, .2, .1], [1., .2, .3, .4, .5]])
                self.assertEqual(trainer.loadDataSet(rows, 2), 2)
                trainer.setTrainMode()
                for _ in range(2):
                    trainer.trainOnBatch()
                self.assertTrue(any(not torch.equal(source[name], tensor) for name, tensor in trainer.model.state_dict().items()))
                for name, tensor in source.items():
                    self.assertTrue(torch.equal(tensor, data['stateDict'][name]))
                self.assertEqual({parameter.device.type for parameter in trainer.model.parameters()}, {'cpu'})
                trainer.setEvaluationMode()
                trainer.updateBatchSize(1)
                self.assertTrue(numpy.isfinite(trainer.evaluateBatch()))

                def memorySave(project, code, metadata, model, overwrite):
                    self.assertFalse(overwrite)
                    return model_store._decodeInferenceData(save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)}), code)

                with mock.patch.object(safetensors_training, 'saveInferenceModel', side_effect = memorySave):
                    result = trainer.save({'lossAverage': .25})
                self.assertEqual(result['trainingSource']['revision'], data['revision'])
                self.assertEqual(result['inputs'], data['inputs'])
                loaded = inference.createInferenceModel(result, device = 'cpu')
                inputs = rows[:, 1:].reshape(3, 2, 2)
                with torch.inference_mode():
                    torch.testing.assert_close(loaded.forward(inputs), trainer.model(inputs))

    def testBadDatasetAndInvalidWeightsNeverReachCheckpointSave(self):
        trainer = trainerFor(modelData())
        for rows in ([], [[0, 1]], [[2., 1, 2, 3, 4]], [[0., float('nan'), 2, 3, 4]]):
            with self.subTest(rows = rows), self.assertRaises(ValueError):
                trainer.loadDataSet(rows, 1)
        data = modelData()
        data['stateDict']['output.bias'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            trainerFor(data)

    def testOutputIdentityAndExistingCheckpointAreRejected(self):
        with self.assertRaisesRegex(ValueError, 'different model code'):
            trainerFor(modelData(), 'source')
        for output in ('../escape', 'NUL'):
            with self.subTest(output = output), self.assertRaises(ValueError):
                trainerFor(modelData(), output)
        with mock.patch.object(Path, 'exists', return_value = True), \
             mock.patch.object(safetensors_training, 'loadInferenceData') as load:
            with self.assertRaises(FileExistsError):
                safetensors_training.SafetensorsTrainer('memory-project', 'SOURCE', 'OUTPUT')
            load.assert_not_called()

    def testNewJSONFieldsDoNotRequireControlKeyAndPreserveLegacyRequirement(self):
        settings = dict(example(), outputNeuralNetworkCode = 'OUTPUT')
        result = training_input.validate(settings)
        self.assertEqual(result['controlKey'], '')
        self.assertEqual(result['outputNeuralNetworkCode'], 'OUTPUT')
        with self.assertRaisesRegex(ValueError, 'controlKey'):
            training_input.validate(example())
        with self.assertRaisesRegex(ValueError, 'analysisConfig'):
            training_input.validate(dict(settings, analysisConfig = {'15': {}}))

    def testProtectedDBModelCannotUseNewOutputToBypassAuthentication(self):
        jobs = jobsFor()
        settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE', outputNeuralNetworkCode = 'OUTPUT'))
        with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {'SOURCE': {}}), \
             mock.patch.object(safetensors_training, 'SafetensorsTrainer') as constructor:
            result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
        self.assertFalse(result['result'])
        self.assertIn('control-key', result['message'])
        constructor.assert_not_called()
        self.assertEqual(jobs._ResearchJobs__neuralNetwork_processQueues, [])

    def testManagerQueuesSeparateModelAndDoesNotExposeSubmittedKey(self):
        jobs = jobsFor()
        trainer = trainerFor(modelData())
        settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE', outputNeuralNetworkCode = 'OUTPUT', controlKey = 'private-secret'))
        with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
             mock.patch.object(safetensors_training, 'SafetensorsTrainer', return_value = trainer):
            result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
        self.assertTrue(result['result'])
        self.assertEqual(result['outputNeuralNetworkCode'], 'OUTPUT')
        process = jobs._ResearchJobs__neuralNetwork_processes[result['processCode']]
        self.assertEqual(process['neuralNetworkCode'], 'OUTPUT')
        self.assertEqual(process['sourceNeuralNetworkCode'], 'SOURCE')
        self.assertNotIn('controlKey', process)
        self.assertNotIn('SOURCE', jobs._ResearchJobs__neuralNetworks)

    def testRealResearchJobLabelsBuildsInputsTrainsAndReachesCheckpointBoundary(self):
        for version in (1, 2):
            with self.subTest(formatVersion = version):
                jobs = jobsFor()
                jobs._ResearchJobs__neuralNetwork_processes['old-failure'] = {'neuralNetworkCode': 'OUTPUT', 'status': 'ERROR'}
                sourceLog = {'startTime': 1, 'endTime': 2, 'target': 'BTCUSDT', 'lossAverage': .5,
                             'targetRange': [0, 1], 'controlKey': 'private-secret'}
                data = modelData(version = version, trainingLogs = [sourceLog])
                settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE',
                    outputNeuralNetworkCode = 'OUTPUT', nEpochs = 1, batchSize = 2, trainingDevice = 'cpu'))
                prices = [100, 103, 101, 98, 102, 105, 101, 97, 103, 106, 102, 96, 104, 107, 103, 95]
                klines = [[1704067200 + index * 60, 1704067259 + index * 60,
                           price, price + .1, price - .1, price, 5, index + 1, price * (index + 1), 1, price]
                          for index, price in enumerate(prices)]
                saved = []

                def memorySave(project, code, metadata, model, overwrite):
                    self.assertFalse(overwrite)
                    self.assertTrue(any(not torch.equal(data['stateDict'][name], tensor)
                                        for name, tensor in model.state_dict().items()))
                    blob = save(model.state_dict(), metadata = {'metadata': json.dumps(metadata)})
                    loaded = model_store._decodeInferenceData(blob, code)
                    saved.append((blob, loaded))
                    return loaded

                with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
                     mock.patch.object(safetensors_training, 'loadInferenceData', return_value = data), \
                     mock.patch.object(Path, 'exists', return_value = False), \
                     mock.patch.object(safetensors_training, 'saveInferenceModel', side_effect = memorySave) as publish:
                    result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
                    self.assertTrue(result['result'], result)
                    jobs._ResearchJobs__processNeuralNetworks()
                    request = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData['klineFetchRequestRID']
                    jobs._ResearchJobs__farr_onKlineFetchRequestResponse('DATAMANAGER', request,
                                                                        {'result': 'SDF', 'data': klines})
                    for _ in range(100):
                        jobs._ResearchJobs__processNeuralNetworks()
                        if jobs._ResearchJobs__neuralNetwork_currentProcessCode is None:
                            break
                    self.assertIsNone(jobs._ResearchJobs__neuralNetwork_currentProcessCode)
                    publish.assert_called_once()
                    output = jobs._ResearchJobs__neuralNetworks['OUTPUT']
                    self.assertEqual(output['status'], 'STANDBY')
                    self.assertEqual(len(output['trainingLogs']), 2)
                    self.assertNotIn('private-secret', json.dumps(output))
                    self.assertNotIn('instance', output)
                    self.assertNotIn('trainingProcessCode', output)
                    beforeRestart = jobs._ResearchJobs__far_getResearchTrainingResult('MAIN', 1, 'OUTPUT')
                    self.assertEqual(beforeRestart['total'], 2)
                    blob, loaded = saved[0]
                    with mock.patch.object(Path, 'open', return_value = io.BytesIO(blob)):
                        stored = stored_models.StoredTrainingModels('memory-project')._read(Path('memory'), 'OUTPUT', len(blob))
                    self.assertEqual(stored['trainingLogs'], output['trainingLogs'])
                    restarted = jobsFor()
                    restarted._ResearchJobs__storedModelIndex = mock.Mock()
                    restarted._ResearchJobs__storedModelIndex.snapshot.return_value = ({'OUTPUT': stored}, {})
                    self.assertEqual(restarted._ResearchJobs__far_getResearchTrainingResult('MAIN', 2, 'OUTPUT'), beforeRestart)
                    model = inference.createInferenceModel(loaded, device = 'cpu')
                    prediction = model.forward(torch.zeros(2, 6 if version == 1 else 2))
                    self.assertEqual(tuple(prediction.shape), (1,))
                    self.assertTrue(torch.isfinite(prediction).all().item())
                    self.assertFalse(any(call.kwargs.get('targetProcess') == 'MODELSTORE'
                                         for call in jobs.ipcA.sendFAR.call_args_list))

    def testFailedTrainingAndFetchReleaseTensorsAndAllowSameOutputRetry(self):
        for failure in ('training', 'fetch'):
            with self.subTest(failure = failure):
                jobs = jobsFor()
                settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE',
                                                         outputNeuralNetworkCode = 'OUTPUT', trainingDevice = 'cpu'))
                with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
                     mock.patch.object(safetensors_training, 'loadInferenceData', return_value = modelData()), \
                     mock.patch.object(Path, 'exists', return_value = False):
                    result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
                    self.assertTrue(result['result'])
                    jobs._ResearchJobs__processNeuralNetworks()
                    trainer = jobs._ResearchJobs__neuralNetworks['OUTPUT']['instance']
                    trainer.loadDataSet([[0, 1, 2, 3, 4]], 1)
                    trainer.setOptimizer(.01, {'type': 'Adam', 'params': {}})
                    trainer._features = object()
                    if failure == 'training':
                        with mock.patch('builtins.print'):
                            jobs._ResearchJobs__onJobError(ValueError('CPU training failed'))
                    else:
                        request = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData['klineFetchRequestRID']
                        jobs._ResearchJobs__farr_onKlineFetchRequestResponse('DATAMANAGER', request,
                            {'result': False, 'message': 'Kline fetch failed'})
                    self.assertNotIn('OUTPUT', jobs._ResearchJobs__neuralNetworks)
                    self.assertIsNone(trainer.model)
                    self.assertIsNone(trainer._data)
                    self.assertIsNone(trainer._optimizer)
                    self.assertIsNone(trainer._features)
                    self.assertIsNone(jobs._ResearchJobs__neuralNetwork_currentProcessInternalData)
                    self.assertEqual(jobs._ResearchJobs__neuralNetwork_processes[result['processCode']]['status'], 'ERROR')
                    retry = jobs._ResearchJobs__far_runTraining('MAIN', 2, **settings)
                    self.assertTrue(retry['result'], retry)

    def testFailedQueueNotificationReleasesOnlyItsReservation(self):
        jobs = jobsFor()
        jobs._ResearchJobs__neuralNetworks['PROTECTED'] = {'hashedControlKey': b'protected', 'status': 'STANDBY'}
        settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE', outputNeuralNetworkCode = 'OUTPUT', trainingDevice = 'cpu'))
        with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
             mock.patch.object(safetensors_training, 'loadInferenceData', return_value = modelData()), \
             mock.patch.object(Path, 'exists', return_value = False):
            jobs.ipcA.sendPRDEDIT.side_effect = RuntimeError('Notification failed')
            result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
            self.assertFalse(result['result'])
            self.assertEqual(set(jobs._ResearchJobs__neuralNetworks), {'PROTECTED'})
            self.assertEqual(jobs._ResearchJobs__neuralNetwork_processQueues, [])
            jobs.ipcA.sendPRDEDIT.side_effect = None
            self.assertTrue(jobs._ResearchJobs__far_runTraining('MAIN', 2, **settings)['result'])


class SafetensorsDeviceTests(unittest.TestCase):
    def testCLIExplainsExplicitCUDARejectionWithoutEchoingArbitraryManagerMessages(self):
        console = mock.Mock()
        console._closed.is_set.return_value = False
        console._shutdownRequested.is_set.return_value = False
        commands = ResearchCommands(console)
        token = object()
        commands._launches[token] = ('training', {})
        commands.dispatchLaunch(token)
        confirmed = console.request.call_args.args[3]
        confirmed({'responseOn': 'RUNTRAININGREQUEST', 'result': False,
                   'message': 'CUDA was explicitly requested, but CUDA is unavailable'})
        self.assertIn('Choose trainingDevice cpu or auto', console.notify.call_args.args[0])
        confirmed({'responseOn':'RUNTRAININGREQUEST','result':False,
                   'message':'trainingPrecision=16 is unsupported on this device: private-secret'})
        self.assertIn('Select trainingPrecision FP32',console.notify.call_args.args[0])
        self.assertNotIn('private-secret',console.notify.call_args.args[0])
        confirmed({'responseOn': 'RUNTRAININGREQUEST', 'result': False, 'message': 'private-secret'})
        self.assertNotIn('private-secret', console.notify.call_args.args[0])

    def testSelectionDoesNotFollowSourceInferencePreferenceAndUnavailableCUDAFails(self):
        data = modelData()
        data['device'] = 'cuda'
        with mock.patch.object(torch.cuda, 'is_available', return_value = False):
            trainer = trainerFor(data, device = 'auto')
            self.assertEqual(trainer.device, 'cpu')
            self.assertEqual({parameter.device.type for parameter in trainer.model.parameters()}, {'cpu'})
            trainer.close()
            for device in ('cuda', 'cuda:0'):
                with self.subTest(device = device), self.assertRaisesRegex(RuntimeError, 'CUDA.*unavailable'):
                    trainerFor(data, device = device)
        for device in ('gpu', 'mps', 'cuda:1', None, 1):
            with self.subTest(device = device), self.assertRaisesRegex(ValueError, 'device must be'):
                trainerFor(data, device = device)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware is unavailable')
    def testCUDAArchitecturesBackpropagateEvaluateAndSavePortableCPUSnapshots(self):
        for kind in ('MLP', 'CNN', 'RNN'):
            for version in (1, 2):
                with self.subTest(kind = kind, formatVersion = version):
                    data = modelData(kind, version)
                    source = {name: tensor.clone() for name, tensor in data['stateDict'].items()}
                    trainer = trainerFor(data, device = 'cuda')
                    try:
                        self.assertEqual({parameter.device.type for parameter in trainer.model.parameters()}, {'cuda'})
                        trainer.setOptimizer(.01, {'type': 'Adam', 'params': {}})
                        trainer.setLossFunction({'type': 'BCE', 'params': {}})
                        inputs = torch.arange(4 * 2 * trainer.inputSize, dtype = torch.float32).reshape(4, -1) / 100
                        rows = torch.cat((torch.tensor([[0.], [1.], [0.], [1.]]), inputs), dim = 1)
                        trainer.loadDataSet(rows, 2, shuffle = True)
                        self.assertEqual(trainer._data.device.type, 'cpu')
                        batch, labels = trainer._batch()
                        self.assertEqual((batch.device.type, labels.device.type), ('cuda', 'cuda'))
                        trainer.setTrainMode()
                        trainer.trainOnBatch()
                        self.assertTrue(all(parameter.grad is not None and parameter.grad.device.type == 'cuda'
                                            and torch.isfinite(parameter.grad).all().item()
                                            for parameter in trainer.model.parameters()))
                        self.assertTrue(any(not torch.equal(source[name], tensor.cpu())
                                            for name, tensor in trainer.model.state_dict().items()))
                        self.assertTrue(all(torch.equal(source[name], tensor) for name, tensor in data['stateDict'].items()))
                        self.assertTrue(all(state['exp_avg'].device.type == 'cuda'
                                            for state in trainer._optimizer.state.values()))
                        trainer.setEvaluationMode()
                        trainer.updateBatchSize(4)
                        self.assertTrue(numpy.isfinite(trainer.evaluateBatch()))
                        stage = mock.MagicMock()
                        stage.__enter__.return_value = stage
                        stage.name = 'memory-stage.tmp'
                        with mock.patch.object(Path, 'exists', side_effect = [False, True]), \
                             mock.patch.object(Path, 'read_bytes', side_effect = FileNotFoundError), \
                             mock.patch.object(Path, 'mkdir'), mock.patch.object(Path, 'unlink'), \
                             mock.patch.object(model_store.tempfile, 'NamedTemporaryFile', return_value = stage), \
                             mock.patch.object(model_store.os, 'fsync'), mock.patch.object(model_store.os, 'link'):
                            result = trainer.save({'lossAverage': .25})
                        serialized = model_store._decodeInferenceData(stage.write.call_args.args[0], 'OUTPUT')
                        self.assertEqual({tensor.device.type for tensor in result['stateDict'].values()}, {'cpu'})
                        self.assertEqual(result['device'], data['device'])
                        self.assertEqual({parameter.device.type for parameter in trainer.model.parameters()}, {'cuda'})
                        loaded = inference.createInferenceModel(serialized, device = 'cpu')
                        with torch.inference_mode():
                            expected = trainer.model(inputs.reshape(4, 2, trainer.inputSize).to('cuda')).cpu()
                        torch.testing.assert_close(loaded.forward(inputs.reshape(4, 2, trainer.inputSize)), expected,
                                                   rtol = 1e-4, atol = 1e-5)
                    finally:
                        trainer.close()


class SafetensorsMarketFetchTests(unittest.TestCase):
    def queue(self, targets = ('kline', 'depth', 'aggTrade', 'metric'), available = True):
        jobs = jobsFor()
        jobs.ipcA.sendFAR.side_effect = range(1, 100)
        metadata = {key: value for key, value in modelData().items() if key not in ('stateDict', 'revision')}
        fields = {'kline': 'closePrice', 'depth': 'bids0', 'aggTrade': 'quantityBuy', 'metric': 'openInterest'}
        metadata['inputs'] = [{'source': 'raw', 'target': target, 'field': fields[target], 'normalization': 'none'}
                              for target in targets]
        data = model_store._decodeInferenceData(save(inference.createModel(metadata).state_dict(),
            metadata = {'metadata': json.dumps(metadata)}), 'SOURCE')
        if available:
            for target in targets:
                jobs._ResearchJobs__currencies['BTCUSDT'][target + 's_availableRanges'] = [(0, 2000000000)]
        settings = training_input.validate(dict(example(), neuralNetworkCode = 'SOURCE',
            outputNeuralNetworkCode = 'OUTPUT', trainingDevice = 'cpu'))
        with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
             mock.patch.object(safetensors_training, 'loadInferenceData', return_value = data), \
             mock.patch.object(Path, 'exists', return_value = False):
            result = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
        return jobs, result

    def testAllRequiredTargetsWaitForMatchingResponsesAndRetainSimulatorRows(self):
        jobs, result = self.queue()
        self.assertTrue(result['result'], result)
        jobs._ResearchJobs__processNeuralNetworks()
        current = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData
        requests = {target: request for request, target in current['marketFetchRequests'].items()}
        fetches = [call.kwargs['functionParams'] for call in jobs.ipcA.sendFAR.call_args_list
                   if call.kwargs.get('functionID') == 'fetchMarketData']
        self.assertEqual({item['target'] for item in fetches}, {'kline', 'depth', 'aggTrade', 'metric'})
        self.assertEqual(len(fetches), 4)
        timestamp = 1704067200
        rows = {'kline': (timestamp, timestamp + 59, 100, 101, 99, 100, 5, 2, 200, 1, 100, True, 0),
                'depth': (timestamp, timestamp + 59, *range(1, 13), True, 0),
                'aggTrade': (timestamp, timestamp + 59, 2, 3, 4, 5, 200, 300, True, 0),
                'metric': (timestamp, timestamp + 59, 10, 1000, 1.2, True, 0)}
        response = jobs._ResearchJobs__farr_onTrainingMarketDataResponse
        response('OTHER', requests['kline'], {'result': False})
        response('DATAMANAGER', -1, {'result': False})
        self.assertEqual(len(current['marketFetchRequests']), 4)
        for target in ('metric', 'kline', 'depth'):
            response('DATAMANAGER', requests[target], {'result': 'SDF', 'data': [rows[target]]})
            self.assertEqual(current['status'], 0)
            response('DATAMANAGER', requests[target], {'result': False})
            self.assertEqual(jobs._ResearchJobs__neuralNetwork_currentProcessCode, result['processCode'])
        response('DATAMANAGER', requests['aggTrade'], {'result': 'SDF', 'data': [rows['aggTrade']]})
        self.assertEqual(current['status'], 1)
        self.assertEqual(current['klines']['raw'][timestamp], rows['kline'])
        self.assertEqual(current['marketData'], {target: {timestamp: rows[target]}
                         for target in ('depth', 'aggTrade', 'metric')})
        trainer = jobs._ResearchJobs__neuralNetworks['OUTPUT']['instance']
        with mock.patch.object(trainer, 'configureFeatures') as configure:
            jobs._ResearchJobs__processNeuralNetworks()
        self.assertEqual(configure.call_args.kwargs['marketData'], current['marketData'])
        trainer.close()

    def testMissingRequiredDescriptorDoesNotQueueOrKeepTrainer(self):
        jobs, result = self.queue(available = False)
        self.assertFalse(result['result'])
        self.assertIn('unavailable', result['message'])
        self.assertEqual(jobs._ResearchJobs__neuralNetwork_processQueues, [])
        self.assertEqual(jobs._ResearchJobs__neuralNetworks, {})

    def testFailedMalformedAndEmptyTargetResponsesReleaseReservationAndIgnoreLateResponses(self):
        timestamp = 1704067200
        for response in ({'result': 'DNA'}, {'result': 'SDF', 'data': []},
                         {'result': 'SDF', 'data': [(timestamp,)]},
                         {'result': 'SDF', 'data': [(timestamp, timestamp + 59, None, None, None, True, 2)]},
                         {'result': 'SDF', 'data': [(timestamp, timestamp + 59, 10, 1000, 1.2, True, 0)],
                          'fetchRange': (0, 1)}):
            with self.subTest(response = response):
                jobs, result = self.queue(('metric',))
                self.assertTrue(result['result'], result)
                jobs._ResearchJobs__processNeuralNetworks()
                current = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData
                requests = {target: request for request, target in current['marketFetchRequests'].items()}
                trainer = jobs._ResearchJobs__neuralNetworks['OUTPUT']['instance']
                with mock.patch('builtins.print'):
                    jobs._ResearchJobs__farr_onTrainingMarketDataResponse('DATAMANAGER', requests['metric'], response)
                self.assertEqual(jobs._ResearchJobs__neuralNetwork_processes[result['processCode']]['status'], 'ERROR')
                self.assertIsNone(jobs._ResearchJobs__neuralNetwork_currentProcessInternalData)
                self.assertIsNone(trainer.model)
                self.assertNotIn('OUTPUT', jobs._ResearchJobs__neuralNetworks)
                jobs._ResearchJobs__farr_onTrainingMarketDataResponse('DATAMANAGER', requests['kline'], {'result': False})

    def testSparseNonKlineRowsRetainDummyFieldsAndKlineOnlyRequestsStayMinimal(self):
        jobs, result = self.queue(('metric',))
        self.assertTrue(result['result'], result)
        jobs._ResearchJobs__processNeuralNetworks()
        current = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData
        request = next(request for request, target in current['marketFetchRequests'].items() if target == 'metric')
        timestamp = 1704067200
        rows = [(timestamp, timestamp + 59, 10, 1000, 1.2, True, 0),
                (timestamp + 60, timestamp + 119, None, None, None, True, 2)]
        jobs._ResearchJobs__farr_onTrainingMarketDataResponse('DATAMANAGER', request, {'result': 'SDF', 'data': rows})
        self.assertEqual(current['marketData']['metric'], {row[0]: row for row in rows})
        jobs._ResearchJobs__neuralNetworks['OUTPUT']['instance'].close()
        jobs, result = self.queue(('kline',))
        self.assertTrue(result['result'], result)
        jobs._ResearchJobs__processNeuralNetworks()
        self.assertEqual(set(jobs._ResearchJobs__neuralNetwork_currentProcessInternalData['marketFetchRequests'].values()), {'kline'})
        jobs._ResearchJobs__neuralNetworks['OUTPUT']['instance'].close()


class SafetensorsPromptTests(unittest.IsolatedAsyncioTestCase):
    async def testInteractiveCommandQueuesSafetensorsWithoutAskingForControlKey(self):
        console = mock.Mock()
        console._closed.is_set.return_value = False
        console._shutdownRequested.is_set.return_value = False
        console._commands = queue.Queue()
        commands = ResearchCommands(console)
        answers = iter(['safetensors:SOURCE', 'OUTPUT', 'cpu', '', 'BTCUSDT',
                        '2024/01/01 00:00', '2024/02/01 00:00',
                        'Adam', '', '', '', '', '', 'MSE', '', '1', '2', '0.001', '0.01', '16', 'yes'])

        async def ask(label, **options):
            self.assertFalse(options.get('secret', False))
            return next(answers)

        self.assertTrue(await commands.readCommand('training start', ask))
        kind, token = console._commands.get_nowait()
        self.assertEqual(kind, 'research-launch')
        _, params = commands._launches[token]
        self.assertEqual(params['neuralNetworkCode'], 'SOURCE')
        self.assertEqual(params['outputNeuralNetworkCode'], 'OUTPUT')
        self.assertEqual(params['trainingDevice'], 'cpu')
        self.assertEqual(params['controlKey'], '')
        self.assertEqual(params['trainingPrecision'],16)

    async def testPrefixAddsOutputDeviceAndOptionalAnalysisQuestionsWithoutKey(self):
        answers = iter(['safetensors:SOURCE', 'OUTPUT', '', '', 'BTCUSDT',
                        '2024/01/01 00:00', '2024/02/01 00:00',
                        'Adam', '', '', '', '', '', 'MSE', '', '1', '2', '0.001', '0.01', ''])
        labels = []

        async def ask(label):
            labels.append(label)
            return next(answers)

        result = training_input.validate(await training_input.prompt(ask))
        self.assertEqual(labels[0], 'Existing model code (model list): ')
        self.assertEqual(len(labels), 20)
        self.assertEqual(result['neuralNetworkCode'], 'SOURCE')
        self.assertEqual(result['outputNeuralNetworkCode'], 'OUTPUT')
        self.assertEqual(result['controlKey'], '')
        self.assertEqual(result['trainingDevice'], 'auto')
        self.assertNotIn('analysisConfig', result)
        self.assertFalse(any('control' in label.lower() for label in labels))

    async def testOrdinaryModelPreservesAllOriginalQuestions(self):
        answers = iter(['SOURCE', 'BTCUSDT', '2024/01/01 00:00', '2024/02/01 00:00',
                        'Adam', '', '', '', '', '', 'MSE', '', '1', '2', '0.001', '0.01', ''])
        labels = []

        async def ask(label):
            labels.append(label)
            return next(answers)

        result = await training_input.prompt(ask)
        self.assertEqual(len(labels), 17)
        self.assertEqual(labels[:2], ['Existing model code (model list): ',
                                     'Target currency symbol (for example BTCUSDT): '])
        self.assertNotIn('outputNeuralNetworkCode', result)
        self.assertFalse(any('Analysis configuration' in label or 'output model' in label for label in labels))

    async def testAnalysisJSONIsDecodedAndMalformedJSONDoesNotEchoContents(self):
        configuration = {'0': {master + '_Master': False for master in
                               ('SMA', 'EMA', 'WMA', 'BOL', 'DMIxADX', 'IVP', 'MST', 'MFI',
                                'MMACD', 'NES', 'NNA', 'PSAR', 'STS', 'SWING', 'TPD', 'VOL', 'WOI')}}
        answers = iter(['safetensors:SOURCE', 'OUTPUT', '', json.dumps(configuration), 'BTCUSDT',
                        '2024/01/01 00:00', '2024/02/01 00:00',
                        'Adam', '', '', '', '', '', 'MSE', '', '1', '2', '0.001', '0.01', ''])

        async def ask(label):
            return next(answers)

        result = training_input.validate(await training_input.prompt(ask))
        self.assertEqual(result['analysisConfig'][0], configuration['0'])
        invalid = iter(['safetensors:SOURCE', 'OUTPUT', '', '{private-secret'])

        async def invalidAsk(label):
            return next(invalid)

        with self.assertRaisesRegex(ValueError, '^analysisConfig:') as error:
            await training_input.prompt(invalidAsk)
        self.assertNotIn('private-secret', str(error.exception))


class SafetensorsCommandViewTests(unittest.TestCase):
    def testModelViewsExposeKnownSafeMetadataAndErrorsOnlyWhenPresent(self):
        console = mock.Mock()
        commands = ResearchCommands(console)
        self.assertIn('safetensors:SOURCE', commands.help)
        commands.execute('model', ['list'])
        show = console.request.call_args.args[3]
        result = {'result': True, 'neuralNetworks': {'OUTPUT': {
            'type': 'CNN', 'status': 'STORED', 'formatVersion': 2, 'analysisScope': 'combined',
            'sourceNeuralNetworkCode': 'SOURCE', 'headerStatus': 'VALID', 'weightsValidated': False,
            'hashedControlKey': 'private-hash', 'controlKey': 'private-secret', 'inputs': [{'secret': 1}]}}}
        show(result)
        view = console.show.call_args.args[0]
        self.assertEqual(view['items'][0]['formatVersion'], 2)
        self.assertEqual(view['items'][0]['analysisScope'], 'combined')
        self.assertNotIn('checkpointErrors', view)
        self.assertNotIn('private-', json.dumps(view))
        show({**result, 'checkpointErrors': {
            'COLLISION': 'Checkpoint code conflicts with a protected DB model',
            'BROKEN': 'private-secret'}})
        errors = console.show.call_args.args[0]['checkpointErrors']
        self.assertIn('protected DB model', errors['COLLISION'])
        self.assertEqual(errors['BROKEN'], 'Checkpoint inspection failed')
        self.assertNotIn('private-', json.dumps(errors))

    def testMissingModelInfoExplainsItsCheckpointIssue(self):
        console = mock.Mock()
        ResearchCommands(console).execute('model', ['info', 'BROKEN'])
        console.request.call_args.args[3]({'result': True, 'neuralNetworks': {}, 'checkpointErrors': {
            'BROKEN': 'Checkpoint metadata is invalid or unreadable; weights were not loaded',
            'OTHER': 'Checkpoint code conflicts with a protected DB model'}})
        view = console.show.call_args.args[0]
        self.assertEqual(view['items'], [])
        self.assertEqual(set(view['checkpointErrors']), {'BROKEN'})


class ExclusiveCheckpointTests(unittest.TestCase):
    def testExistingOutputNeverReachesSerializer(self):
        data = modelData()
        with mock.patch.object(Path, 'exists', return_value = True), \
             mock.patch('safetensors.torch.save') as serializer:
            with self.assertRaises(FileExistsError):
                model_store.saveInferenceModel('memory-project', 'OUTPUT', {**data, 'neuralNetworkCode': 'OUTPUT'},
                                                inference.createModel(data), overwrite = False)
            serializer.assert_not_called()

    def testRacePublishesWithExclusiveLinkAndAlwaysCleansStage(self):
        data = modelData()
        metadata = {key: value for key, value in data.items() if key not in ('stateDict', 'revision')}
        metadata['neuralNetworkCode'] = 'OUTPUT'
        stage = mock.MagicMock()
        stage.__enter__.return_value = stage
        stage.name = 'memory-stage.tmp'
        for error in (None, FileExistsError('created concurrently')):
            with self.subTest(error = error), \
                 mock.patch.object(Path, 'exists', side_effect = [False, True]), \
                 mock.patch.object(Path, 'read_bytes', side_effect = FileNotFoundError), \
                 mock.patch.object(Path, 'mkdir'), mock.patch.object(Path, 'unlink') as unlink, \
                 mock.patch.object(model_store.tempfile, 'NamedTemporaryFile', return_value = stage), \
                 mock.patch.object(model_store.os, 'fsync'), \
                 mock.patch.object(model_store.os, 'link', side_effect = error) as link, \
                 mock.patch.object(model_store.os, 'replace') as replace:
                if error is None:
                    result = model_store.saveInferenceModel('memory-project', 'OUTPUT', metadata,
                                                             inference.createModel(metadata), overwrite = False)
                    self.assertEqual(result['neuralNetworkCode'], 'OUTPUT')
                else:
                    with self.assertRaises(FileExistsError):
                        model_store.saveInferenceModel('memory-project', 'OUTPUT', metadata,
                                                       inference.createModel(metadata), overwrite = False)
                link.assert_called_once()
                replace.assert_not_called()
                unlink.assert_called_once()


class StoredTrainingModelTests(unittest.TestCase):
    def testHeadersOnlyAreReadAndUnchangedFilesAreCachedWithoutSecrets(self):
        data = modelData()
        metadata = {key: value for key, value in data.items() if key not in ('stateDict', 'revision')}
        metadata.update(controlKey = 'private-secret', hashedControlKey = 'private-hash',
                        trainingLogs = [{'startTime': 1, 'endTime': 2, 'target': 'BTCUSDT',
                                         'lossAverage': .1, 'controlKey': 'private-secret'}])
        blob = save(data['stateDict'], metadata = {'metadata': json.dumps(metadata)})
        sizes = []

        class HeaderReader(io.BytesIO):
            def read(self, size = -1):
                sizes.append(size)
                return super().read(size)

        index = stored_models.StoredTrainingModels('memory-project')
        with mock.patch.object(stored_models, 'inferenceModelPath',
                               side_effect = lambda project, code: Path('memory') / (code + '.safetensors')), \
             mock.patch.object(Path, 'glob', return_value = [Path('memory/SOURCE.safetensors')]), \
             mock.patch.object(Path, 'stat', return_value = types.SimpleNamespace(st_size = len(blob), st_mtime_ns = 1, st_ctime_ns = 1)), \
             mock.patch.object(Path, 'open', side_effect = lambda *args: HeaderReader(blob)) as opened, \
             mock.patch.object(stored_models.time, 'monotonic', side_effect = [0, 2, 3]):
            models, errors = index.snapshot()
            self.assertEqual(errors, {})
            self.assertEqual(models['SOURCE']['status'], 'STORED')
            self.assertFalse(models['SOURCE']['weightsValidated'])
            self.assertEqual(len(models['SOURCE']['trainingLogs']), 1)
            self.assertNotIn('private-', json.dumps(models))
            self.assertEqual(index.snapshot(), (models, errors))
            opened.assert_called_once()
            hidden, collision = index.snapshot(['source'])
            self.assertEqual(hidden, {})
            self.assertIn('SOURCE', collision)
        self.assertEqual(len(sizes), 2)
        self.assertLess(sum(sizes), len(blob))

    def testMalformedHeadersAreReportedWithoutReadingWeightsOrLeakingFileContents(self):
        blob = b'\xff' * 8 + b'private-secret'
        index = stored_models.StoredTrainingModels('memory-project')
        with mock.patch.object(stored_models, 'inferenceModelPath',
                               side_effect = lambda project, code: Path('memory') / (code + '.safetensors')), \
             mock.patch.object(Path, 'glob', return_value = [Path('memory/SOURCE.safetensors')]), \
             mock.patch.object(Path, 'stat', return_value = types.SimpleNamespace(st_size = len(blob), st_mtime_ns = 1, st_ctime_ns = 1)), \
             mock.patch.object(Path, 'open', return_value = io.BytesIO(blob)):
            models, errors = index.snapshot()
        self.assertEqual(models, {})
        self.assertIn('SOURCE', errors)
        self.assertNotIn('private-', json.dumps(errors))

    def testRestartedManagerRetrievesPersistedLogsAndStatus(self):
        jobs = jobsFor()
        jobs.lastError = None
        jobs._ResearchJobs__modelWorker = types.SimpleNamespace(lastError = None)
        stored = {'SOURCE': {'safetensors': True, 'status': 'STORED',
                             'trainingLogs': [{'startTime': 1, 'endTime': 2, 'lossAverage': .5}]}}
        jobs._ResearchJobs__storedModelIndex = mock.Mock()
        jobs._ResearchJobs__storedModelIndex.snapshot.return_value = (stored, {})
        status = jobs._ResearchJobs__far_getResearchJobStatus('MAIN', 1)
        self.assertEqual(status['neuralNetworks']['SOURCE']['status'], 'STORED')
        result = jobs._ResearchJobs__far_getResearchTrainingResult('MAIN', 2, 'SOURCE')
        self.assertTrue(result['result'])
        self.assertEqual(result['items'][0]['lossAverage'], .5)
