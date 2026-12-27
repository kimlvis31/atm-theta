"""CPU/CUDA training adapter for persisted common MLP, CNN and RNN models."""
from copy import deepcopy
import math

import torch

from common.neural_networks.inference import _resolveDevice, createModel, validateModelState
from common.neural_networks.model_store import (inferenceModelPath, loadInferenceData,
                                               saveInferenceModel)
from research.core.cli import training_input
from research.core.cli.result_view import scalarFields, TRAINING_FIELDS


class SafetensorsTrainer:
    """Keep source weights immutable; publish only a separately named checkpoint.

    Feature histories use the same input builder as common inference.
    """
    from research.core.simulation.job_diagnostics import job_stage as __jobStage
    def __init__(self, path_project, neuralNetworkCode, outputNeuralNetworkCode, device = 'auto', trainingPrecision = 32):
        trainingPrecision = training_input.resolve_training_precision(trainingPrecision)
        self.device = _resolveDevice(device)
        self.path_project = path_project
        self.outputCode = outputNeuralNetworkCode
        outputPath = inferenceModelPath(path_project, outputNeuralNetworkCode)
        sourcePath = inferenceModelPath(path_project, neuralNetworkCode)
        if str(sourcePath).casefold() == str(outputPath).casefold():
            raise ValueError('Training output must use a different model code')
        if outputPath.exists():
            raise FileExistsError('The output model already exists')
        data = loadInferenceData(path_project, neuralNetworkCode)
        if data is None:
            raise ValueError('The source safetensors model does not exist')
        validateModelState(data, data.get('stateDict'))
        self.metadata = deepcopy({key: value for key, value in data.items()
                                  if key not in ('stateDict', 'revision')})
        sourceLogs = self.metadata.get('trainingLogs', [])
        if not isinstance(sourceLogs, list):
            raise ValueError('Model trainingLogs must be a list')
        self.trainingLogs = [scalarFields(log, TRAINING_FIELDS) for log in sourceLogs]
        self.metadata['neuralNetworkCode'] = outputNeuralNetworkCode
        # Training selection is independent of the source's inference preference.
        self.model = createModel(data)
        self.model.load_state_dict(data['stateDict'], strict = True)
        self.model.to(device = self.device)
        self.sourceCode = neuralNetworkCode
        self.sourceRevision = data['revision']
        self.inputSize = len(data['inputs']) if data['formatVersion'] == 2 else 6
        self._data = None
        self._optimizer = None
        self._loss = None
        self._features = None
        self.setTrainingPrecision(trainingPrecision)

    def setTrainingPrecision(self, precision):
        from .precision import TrainingPrecision
        policy = TrainingPrecision(precision,self.device)
        policy.validate_model(self.model,(1,self.getNKlines(),self.inputSize))
        self.trainingPrecision,self._training_precision = policy.bits,policy

    def getNKlines(self):
        return self.metadata['nKlines']

    def buildSample(self, timestamp, klines):
        if self.metadata['formatVersion'] != 2:
            raise ValueError('Version 1 uses the established six-column normalization')
        if self._features is None:
            raise ValueError('Training feature histories must be configured')
        sample = self._features.build(int(timestamp))
        if sample is None:
            return None
        return sample.flatten().numpy()

    @__jobStage('training_features', device_attr='device')
    def configureFeatures(self, klines, analysisConfig = None, precisions = None, marketData = None):
        if self.metadata['formatVersion'] == 2:
            from research.core.training.feature_data import TrainingFeatureData
            self._features = TrainingFeatureData(self.metadata, klines, analysisConfig,
                                                  precisions = precisions, path_project = self.path_project,
                                                  sourceCode = self.sourceCode, marketData = marketData,
                                                  device = self.device)

    def setOptimizer(self, learningRate, optimizerDescription):
        description = training_input._optimizer(optimizerDescription)
        learningRate = training_input._number(learningRate, 'learningRate', minimum = 1e-6,
                                              maximum = 1, exclusiveMinimum = True)
        self._optimizer = getattr(torch.optim, description['type'])(
            self.model.parameters(), lr = learningRate, **description['params'])

    def setLossFunction(self, lossFunctionDescription):
        description = training_input._loss(lossFunctionDescription)
        constructor = {'MSE': torch.nn.MSELoss, 'MAE': torch.nn.L1Loss,
                       'BCE': torch.nn.BCELoss}[description['type']]
        self._loss = constructor(**description['params'])

    @__jobStage('training_dataset', device_attr='device')
    def loadDataSet(self, dataSet, batch_size, shuffle = False):
        data = torch.as_tensor(dataSet, dtype = torch.float32, device = 'cpu').detach().clone()
        if data.ndim != 2 or data.shape[1] != 1 + self.getNKlines() * self.inputSize or data.shape[0] < 1:
            raise ValueError('Training dataset dimensions do not match model metadata')
        if not torch.isfinite(data).all().item() or ((data[:, 0] < 0) | (data[:, 0] > 1)).any().item():
            raise ValueError('Training dataset must be finite with labels in [0, 1]')
        self._data = data
        return self.updateBatchSize(batch_size, shuffle)

    def updateBatchSize(self, batch_size, shuffle = False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batchSize must be a positive integer')
        if self._data is None:
            raise ValueError('No training dataset is loaded')
        self._batchSize = batch_size
        self._shuffle = shuffle
        self._nBatches = math.ceil(self._data.shape[0] / batch_size)
        self.resetIterator()
        return self._nBatches

    def resetIterator(self):
        self._batchIndex = 0
        nSamples = self._data.shape[0]
        self._indexes = torch.randperm(nSamples) if self._shuffle else torch.arange(nSamples)

    def unloadDataSet(self):
        self._data = None

    def close(self):
        """Release training tensors and feature histories after success or failure."""
        self._data = None
        self._indexes = None
        self._features = None
        self._optimizer = None
        self._loss = None
        self._training_precision = None
        self.model = None

    def setTrainMode(self):
        self.model.train()

    def setEvaluationMode(self):
        self.model.eval()

    def _batch(self):
        if self._data is None or self._loss is None:
            raise ValueError('Training dataset and loss must be configured')
        indexes = self._indexes[self._batchIndex * self._batchSize:(self._batchIndex + 1) * self._batchSize]
        self._batchIndex = (self._batchIndex + 1) % self._nBatches
        inputs = self._data[indexes, 1:].reshape(-1, self.getNKlines(), self.inputSize)
        labels = self._data[indexes, :1]
        return inputs.to(device = self.device), labels.to(device = self.device)

    def trainOnBatch(self):
        if self._optimizer is None:
            raise ValueError('Training optimizer must be configured')
        inputs, labels = self._batch()
        self._optimizer.zero_grad(set_to_none = True)
        loss = self._loss(self._training_precision.forward(self.model,inputs), labels)
        if not torch.isfinite(loss).item():
            raise ValueError('Training loss is not finite; checkpoint was not saved')
        if self.trainingPrecision==16:
            self._training_precision.step(loss,self._optimizer)
        else:
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()
                   for parameter in self.model.parameters()):
                raise ValueError('Training gradients are not finite; checkpoint was not saved')
            self._optimizer.step()

    def evaluateBatch(self):
        inputs, labels = self._batch()
        with torch.inference_mode():
            loss = self._loss(self._training_precision.forward(self.model,inputs), labels)
        if not torch.isfinite(loss).item():
            raise ValueError('Evaluation loss is not finite; checkpoint was not saved')
        return float(loss.item())

    @__jobStage('training_save', device_attr='device')
    def save(self, trainingLog):
        metadata = deepcopy(self.metadata)
        metadata['trainingPrecision'] = self.trainingPrecision
        metadata['trainingSource'] = {'neuralNetworkCode': self.sourceCode,
                                      'revision': self.sourceRevision}
        metadata['trainingLogs'] = [*metadata.get('trainingLogs', []), deepcopy(trainingLog)]
        return saveInferenceModel(self.path_project, self.outputCode, metadata, self.model,
                                   overwrite = False)
