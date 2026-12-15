"""Independent dependency-driven combined analysis schedules, measured in seconds."""
from copy import deepcopy
import math
from common.logs.logger import getLogger


def _sameValues(left, right):
    """Compare bounded dependency snapshots without array truth conversion."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_sameValues(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(_sameValues(a, b) for a, b in zip(left, right))
    import numpy as np
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray) or left.shape != right.shape or left.dtype != right.dtype:
            return False
        if left.dtype.hasobject:
            return all(_sameValues(a, b) for a, b in zip(left.flat, right.flat))
        if left.dtype.kind in 'fc':
            return bool(np.array_equal(left, right, equal_nan = True))
        return bool(np.array_equal(left, right))
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)) and math.isnan(left) and math.isnan(right):
        return True
    return bool(left == right)


class CombinedAnalysis:
    def __init__(self, configuration, analysisParams, neuralNetworks, modules):
        self.retention = {'raw': 0, 'base': {}, 'analysis': {}}
        self.results, self.errors = {}, {}
        self._nodes, self._linearized = {}, {}
        self._snapshot = None
        self._fieldOwners = {}
        self._timestamp = None
        self._clock = None
        self._analysisParams = analysisParams
        for interval, parameters in analysisParams.items():
            for settings in parameters.values():
                model = neuralNetworks.get(settings.get('nnCode'))
                if model is not None and callable(getattr(model, 'getInputs', None)) and model.getInputs() is not None:
                    if model.getAnalysisScope() != 'interval':
                        raise ValueError('Interval NNA requires interval analysisScope')
                    for dependency in self._modelDependencies(model):
                        if dependency['source'] == 'combined':
                            raise ValueError('Interval NNA cannot depend on combined analyses')
                        if dependency['source'] != 'raw' and dependency.get('intervalID') != interval:
                            raise ValueError('Interval NNA input intervalID must match its configured interval')
                        self._validate(dependency, configuration)
                        self._retain(dependency)
        for code, settings in configuration.items():
            isNNA = settings.get('analysisType') == 'NNA'
            model = neuralNetworks.get(settings.get('nnCode')) if isNNA else None
            if isNNA:
                if model is None or model.getAnalysisScope() != 'combined' or model.getInputs() is None:
                    raise ValueError('Combined NNA requires a combined version 2 model: ' + code)
                dependencies, minimum = self._modelDependencies(model), model.getMinInterval()
            else:
                if settings.get('analysisType') not in modules:
                    raise ValueError('Unknown combined analysis type: ' + str(settings.get('analysisType')))
                dependencies, minimum = deepcopy(settings.get('dependencies', [])), settings.get('minInterval', 0)
            if isinstance(minimum, bool) or not isinstance(minimum, (int, float)) or not math.isfinite(minimum) or minimum < 0:
                raise ValueError('minInterval must be finite nonnegative seconds')
            if not dependencies:
                raise ValueError('Combined analyses require nonempty dependencies')
            for dependency in dependencies:
                self._validate(dependency, configuration)
                self._retain(dependency)
            self._nodes[code] = {'settings': deepcopy(settings), 'dependencies': dependencies, 'minimum': minimum,
                                 'last': None, 'seen': None, 'dirty': False, 'ready': False, 'valid': False, 'model': model, 'nna': isNNA,
                                 'function': None if isNNA else modules[settings['analysisType']]['FN_GENERATE']}
            self.results[code] = {}
        self._order, visiting = [], set()
        def visit(code):
            if code in visiting:
                raise ValueError('Cyclic combined dependency: ' + code)
            if code in self._order:
                return
            visiting.add(code)
            for dependency in self._nodes[code]['dependencies']:
                if dependency['source'] == 'combined':
                    target = dependency['target']
                    if self._nodes[code]['nna'] and self._nodes[target]['nna']:
                        raise ValueError('Combined NNA cannot depend on another combined NNA')
                    if not self._nodes[code]['nna'] and self._nodes[target]['nna']:
                        raise ValueError('General combined analysis cannot depend on combined NNA')
                    visit(target)
            visiting.remove(code)
            self._order.append(code)
        for code in self._nodes:
            visit(code)
        self._order.sort(key = lambda code: self._nodes[code]['nna'])
        self._keep = {code: 1 for code in self._nodes}
        self._dataDependencies = {}
        for node in self._nodes.values():
            for dependency in node['dependencies']:
                if dependency['source'] == 'combined':
                    code = dependency['target']
                    self._keep[code] = max(self._keep[code], dependency['referenceLength'])
                else:
                    key = (dependency['source'], dependency['target'], dependency.get('intervalID'))
                    if key not in self._dataDependencies or self._dataDependencies[key]['referenceLength'] < dependency['referenceLength']:
                        self._dataDependencies[key] = dependency

    def _modelDependencies(self, model):
        return [{**item, 'referenceLength': model.getNKlines()} for item in model.getInputs() or []]

    def _validate(self, dependency, configuration):
        if not isinstance(dependency, dict) or dependency.get('source') not in ('raw', 'aggregated', 'analysis', 'combined'):
            raise ValueError('Invalid combined dependency')
        source, target, length = dependency['source'], dependency.get('target'), dependency.get('referenceLength')
        if type(length) is not int or length < 1:
            raise ValueError('referenceLength must be a positive integer')
        if source in ('raw', 'aggregated') and target not in ('kline', 'depth', 'aggTrade', 'metric'):
            raise ValueError('Unknown market data dependency')
        if source in ('aggregated', 'analysis'):
            interval = dependency.get('intervalID')
            if type(interval) is not int or interval not in range(15):
                raise ValueError('Invalid dependency intervalID')
            if interval not in self._analysisParams:
                raise ValueError('Missing dependency interval: ' + str(interval))
            if source == 'analysis' and target not in self._analysisParams.get(interval, {}):
                raise ValueError('Missing interval analysis dependency: ' + str(target))
        if source == 'combined' and target not in configuration:
            raise ValueError('Missing combined dependency: ' + str(target))

    def _retain(self, dependency):
        source, length = dependency['source'], dependency['referenceLength']
        if source == 'raw':
            self.retention['raw'] = max(self.retention['raw'], length)
        elif source == 'aggregated':
            interval = dependency['intervalID']
            self.retention['base'][interval] = max(self.retention['base'].get(interval, 0), length)
        elif source == 'analysis':
            lengths = self.retention['analysis'].setdefault(dependency['intervalID'], {})
            code = dependency['target']
            lengths[code] = max(lengths.get(code, 0), length)

    def _history(self, dependency, raw, aggregated):
        source, target = dependency['source'], dependency['target']
        if source == 'raw': history = raw.get(target, {})
        elif source == 'combined': history = self.results.get(target, {})
        else: history = aggregated.get(dependency['intervalID'], {}).get(target, {})
        if source == 'combined':
            keys = list(history)[-dependency['referenceLength']:]
        else:
            from common.auxiliaries import getTimestampList_byNTicks
            interval = 0 if source == 'raw' else dependency['intervalID']
            keys = reversed(getTimestampList_byNTicks(intervalID = interval, timestamp = self._timestamp, nTicks = dependency['referenceLength']))
            keys = [key for key in keys if key in history]
        return {key: deepcopy(history[key]) for key in keys}

    def update(self, timestamp, now, dataRaw, dataAggregated):
        self._timestamp = timestamp
        raw, aggregated = {}, {}
        for dependency in self._dataDependencies.values():
            history = self._history(dependency, dataRaw, dataAggregated)
            target = dependency['target']
            if dependency['source'] == 'raw':
                raw.setdefault(target, {}).update(history)
            else:
                aggregated.setdefault(dependency['intervalID'], {}).setdefault(target, {}).update(history)
        self._snapshot = (raw, aggregated)
        return self._execute(now)

    def flush(self, now):
        return self._execute(now)

    def advanceBefore(self, now):
        """Replay only pending deadlines strictly before the next market update."""
        if self._snapshot is None:
            return deepcopy(self._linearized)
        while True:
            deadlines = [max(node['last'] + node['minimum'], self._clock)
                         for node in self._nodes.values()
                         if node['dirty'] and node['ready'] and node['last'] is not None]
            if not deadlines or min(deadlines) >= now:
                break
            self._execute(min(deadlines))
        return deepcopy(self._linearized)

    def isDue(self, now):
        return any(node['dirty'] and node['ready'] and (node['last'] is None or now >= node['last'] + node['minimum']) for node in self._nodes.values())

    def _invalidate(self, code, node, now):
        node['valid'] = False
        for key, owner in self._fieldOwners.items():
            if owner == code:
                self._linearized[key] = None
        if node['nna']:
            self._linearized['combined_' + code + '_NNA'] = None
        self.results[code].clear()

    def _execute(self, now):
        if self._snapshot is None:
            return deepcopy(self._linearized)
        self._clock = now
        raw, aggregated = self._snapshot
        for code in self._order:
            node = self._nodes[code]
            histories = [self._history(dep, raw, aggregated) for dep in node['dependencies']]
            if not _sameValues(node['seen'], histories):
                node['seen'], node['dirty'] = deepcopy(histories), True
            node['ready'] = all(len(history) >= dep['referenceLength'] and
                                (dep['source'] != 'combined' or self._nodes[dep['target']]['valid'])
                                for dep, history in zip(node['dependencies'], histories))
            if not node['ready']:
                self._invalidate(code, node, now)
                continue
            if not node['dirty'] or (node['last'] is not None and now < node['last'] + node['minimum']):
                continue
            node['last'], node['dirty'] = now, False
            try:
                safeRaw, safeAggregated, safeCombined = {}, {}, {}
                for dependency, history in zip(node['dependencies'], histories):
                    target, source = dependency['target'], dependency['source']
                    if source == 'raw': safeRaw.setdefault(target, {}).update(deepcopy(history))
                    elif source == 'combined': safeCombined.setdefault(target, {}).update(deepcopy(history))
                    else: safeAggregated.setdefault(dependency['intervalID'], {}).setdefault(target, {}).update(deepcopy(history))
                settings = node['settings']
                if node['nna']:
                    from common.neural_networks.features import evaluateNNA
                    value = evaluateNNA(node['model'], self._timestamp, safeRaw, safeAggregated, safeCombined, settings.get('alpha', 0.5), settings.get('beta', 2))
                    result = {'NNA': value}
                else:
                    result = node['function'](timestamp = self._timestamp, dataRaw = safeRaw, dataAggregated = safeAggregated, dataCombined = safeCombined, **deepcopy(settings.get('params', {})))
                if not isinstance(result, dict):
                    raise ValueError('Combined analysis must return a dictionary')
                for field in result:
                    if not isinstance(field, str) or not field:
                        raise ValueError('Combined result fields must be nonempty strings')
                    key = 'combined_' + code + '_' + field
                    if key in self._fieldOwners and self._fieldOwners[key] != code:
                        raise ValueError('Combined result field collision: ' + key)
                for field in result:
                    self._fieldOwners['combined_' + code + '_' + field] = code
                for key, owner in self._fieldOwners.items():
                    if owner == code:
                        self._linearized[key] = None
                self.results[code][now] = deepcopy(result)
                node['valid'] = not node['nna'] or result['NNA'] is not None
                while len(self.results[code]) > self._keep[code]:
                    del self.results[code][min(self.results[code])]
                for field, value in result.items():
                    self._linearized['combined_' + code + '_' + field] = deepcopy(value)
                self.errors.pop(code, None)
            except Exception as error:
                self.errors[code] = str(error)
                getLogger(__name__).exception('Combined analysis failed: %s', code)
                self._invalidate(code, node, now)
        return deepcopy(self._linearized)
