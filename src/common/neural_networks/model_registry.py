#Python Modules
import os
import json
import threading
import weakref


_models = weakref.WeakValueDictionary()
_lock = threading.Lock()


def createInferenceModel(modelData, device = None):
    # Keep imports used by dedicated clients free of the Torch runtime.
    from common.neural_networks.inference import createInferenceModel as createModel
    return createModel(modelData, device = device)


def getInferenceModel(path_project, neuralNetworkCode, modelData):
    revision = modelData['revision']
    if type(modelData['formatVersion']) is not int or modelData['formatVersion'] not in (1, 2) or not isinstance(revision, str) or not revision:
        raise ValueError('Invalid inference model version')
    key = (os.path.normcase(os.path.realpath(path_project)), neuralNetworkCode,
           revision, modelData.get('neuralNetworkCode'), modelData['formatVersion'],
           modelData['neuralNetworkType'], modelData['device'],
           modelData['nKlines'], modelData['hiddenSize'], modelData.get('analysisScope') if modelData['formatVersion'] == 2 else None,
           modelData.get('minInterval') if modelData['formatVersion'] == 2 else None,
           json.dumps(modelData.get('inputs'), sort_keys = True, separators = (',', ':')) if modelData['formatVersion'] == 2 else None)
    with _lock:
        model = _models.get(key)
        if model is None:
            model = createInferenceModel(modelData)
            _models[key] = model
        return model
