"""Research training precision for legacy MLPs; shared models remain unchanged."""
import torch

from common.neural_networks.neural_networks import neuralNetwork_MLP
from .precision import TrainingPrecision


class ResearchMLP(neuralNetwork_MLP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,**kwargs)
        self.trainingPrecision,self._training_precision = 32,None

    def validateTrainingPrecision(self, precision):
        model = self._neuralNetwork_MLP__nnModel
        policy = TrainingPrecision(precision,next(model.parameters()).device)
        policy.validate_model(model,(1,self.getNKlines()*6))
        return policy

    def setTrainingPrecision(self, precision):
        self._training_precision = self.validateTrainingPrecision(precision)
        self.trainingPrecision = self._training_precision.bits

    def _training_batch(self):
        first = self._neuralNetwork_MLP__dataSet_batchIndex*self._neuralNetwork_MLP__dataSet_batchSize
        indexes = self._neuralNetwork_MLP__dataSet_accessIndexes[first:first+self._neuralNetwork_MLP__dataSet_batchSize]
        self._neuralNetwork_MLP__dataSet_batchIndex = (self._neuralNetwork_MLP__dataSet_batchIndex+1)%self._neuralNetwork_MLP__dataSet_nBatches
        data = self._neuralNetwork_MLP__dataSet
        return data[indexes,1:],data[indexes,:1]

    def trainOnBatch(self):
        if self.trainingPrecision==32:
            return super().trainOnBatch()
        inputs,labels = self._training_batch()
        optimizer = self._neuralNetwork_MLP__optimizer
        optimizer.zero_grad()
        output = self._training_precision.forward(self._neuralNetwork_MLP__nnModel,inputs)
        loss = self._neuralNetwork_MLP__lossFunction(output,labels)
        if not torch.isfinite(loss).item():
            raise ValueError('Training loss is not finite; checkpoint was not saved')
        self._training_precision.step(loss,optimizer)

    def evaluateBatch(self):
        if self.trainingPrecision==32:
            return super().evaluateBatch()
        inputs,labels = self._training_batch()
        with torch.inference_mode():
            output = self._training_precision.forward(self._neuralNetwork_MLP__nnModel,inputs)
            loss = self._neuralNetwork_MLP__lossFunction(output,labels)
        if not torch.isfinite(loss).item():
            raise ValueError('Evaluation loss is not finite; checkpoint was not saved')
        return float(loss.item())
