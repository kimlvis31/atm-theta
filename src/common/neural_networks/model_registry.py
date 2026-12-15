#ATM Modules
from common.neural_networks.inference import createInferenceModel

#Python Modules
import os
import threading
import weakref


_models = weakref.WeakValueDictionary()
_lock = threading.Lock()


def getInferenceModel(path_project, neuralNetworkCode, modelData):
    revision = modelData['revision']
    if modelData['formatVersion'] != 1 or not isinstance(revision, str) or not revision:
        raise ValueError('Invalid inference model version')
    key = (os.path.normcase(os.path.realpath(path_project)), neuralNetworkCode,
           revision, modelData.get('neuralNetworkCode'), modelData['formatVersion'],
           modelData['neuralNetworkType'], modelData['device'],
           modelData['nKlines'], modelData['hiddenSize'])
    with _lock:
        model = _models.get(key)
        if model is None:
            model = createInferenceModel(modelData)
            _models[key] = model
        return model
