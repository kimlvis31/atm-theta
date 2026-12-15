"""Causal, minute-by-minute replay of shared inference features for training."""
from copy import deepcopy
import inspect

from common import auxiliaries, constants
from common.market_analysis import analyzers
from common.market_analysis.combined_analysis import CombinedAnalysis
from common.market_analysis.analysis_order import getHistoryTimestamp
from common.market_analysis.configuration import decodeConfiguration
from common.market_data.aggregators import aggregator_kline
from common.neural_networks.features import buildInputTensor, validateInputs


class _CapturedCombined(CombinedAnalysis):
    """Retain training windows, including executions between market updates."""
    def __init__(self, configuration, parameters, models, lengths):
        super().__init__(configuration, parameters, models, analyzers.COMBINED_ANALYSES)
        self.histories = {code: {} for code in lengths}
        self.lengths = lengths

    def _execute(self, now):
        result = super()._execute(now)
        if self.errors:
            raise ValueError('Training combined analysis failed: ' + str(self.errors))
        for code, history in self.histories.items():
            if not self.results[code]:
                history.clear()
                continue
            history.update(deepcopy(self.results[code]))
            while len(history) > self.lengths[code]:
                del history[min(history)]
        return result


class TrainingFeatureData:
    """Build CPU tensors using the live/simulator aggregators and analyzers.

    Stored eleven-column training rows describe completed one-minute candles.
    Every aggregate and indicator is replayed only through the requested minute;
    the active larger candle is therefore included without later minute data.
    """
    def __init__(self, metadata, klines, analysisConfig = None, *, precisions = None,
                 path_project = None, sourceCode = None):
        if metadata.get('formatVersion') != 2:
            raise ValueError('TrainingFeatureData requires formatVersion 2')
        self.inputs = deepcopy(metadata.get('inputs'))
        if metadata.get('analysisScope') not in ('interval', 'combined'):
            raise ValueError('Training analysisScope must be interval or combined')
        validateInputs(self.inputs, metadata.get('analysisScope'))
        self.nKlines = metadata.get('nKlines')
        if type(self.nKlines) is not int or self.nKlines < 1:
            raise ValueError('nKlines must be a positive integer')
        if not isinstance(klines, dict):
            raise ValueError('Training klines must be an openTime-to-row map')
        self._source = {}
        for timestamp, row in klines.items():
            if type(timestamp) is not int or timestamp % 60 or not isinstance(row, (list, tuple)) or len(row) not in (11, 13) or row[0] != timestamp:
                raise ValueError('Training klines require minute timestamps and 11 or 13 columns')
            self._source[timestamp] = tuple(row) if len(row) == 13 else (*row, True, constants.FORMATTEDDATATYPE_FETCHED)
        self._first = min(self._source) if self._source else None
        self._precisions = deepcopy(precisions)
        self._configuration = decodeConfiguration(analysisConfig) if analysisConfig is not None else {}
        self._parameters, self._models, self._combined = {}, {}, {}
        self._combinedLengths = {}
        self._required = {'base': {}, 'analysis': {}}
        blocked = {code for code in (sourceCode, metadata.get('neuralNetworkCode')) if code is not None}
        allParameters = {}
        for interval, settings in self._configuration.items():
            if interval == 'combined':
                continue
            try:
                parameters, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(settings)
            except Exception as error:
                raise ValueError('Invalid training analysisConfig interval ' + str(interval) + ': ' + str(error)) from error
            if invalid:
                raise ValueError('Invalid training analysisConfig interval ' + str(interval) + ': ' + str(dict(invalid)))
            allParameters[interval] = parameters

        visiting, visited = set(), set()
        def require(spec, length):
            source, target = spec['source'], spec['target']
            if source in ('raw', 'aggregated'):
                if target != 'kline':
                    raise ValueError('Training supplies only kline data; missing target: ' + target)
                if source == 'aggregated':
                    interval = spec['intervalID']
                    self._parameters.setdefault(interval, {})
                    self._required['base'][interval] = max(self._required['base'].get(interval, 0), length)
                return
            key = (source, spec.get('intervalID'), target)
            if source == 'combined':
                self._combinedLengths[target] = max(self._combinedLengths.get(target, 0), length)
            else:
                lengths = self._required['analysis'].setdefault(spec['intervalID'], {})
                lengths[target] = max(lengths.get(target, 0), length)
            if key in visiting:
                raise ValueError('Cyclic training analysis dependency: ' + str(key))
            if key in visited:
                return
            visiting.add(key)
            if source == 'combined':
                settings = self._configuration.get('combined', {}).get(target)
                if settings is None:
                    raise ValueError('Missing training combined analysis: ' + target)
                if settings['analysisType'] == 'NNA':
                    raise ValueError('Training inputs cannot depend on a combined NNA: ' + target)
                self._combined[target] = settings
                for dependency in settings['dependencies']:
                    require(dependency, dependency['referenceLength'])
            else:
                interval = spec['intervalID']
                settings = allParameters.get(interval, {}).get(target)
                if settings is None:
                    raise ValueError('Missing training interval analysis: ' + str(interval) + '/' + target)
                kind = next((kind for kind in analyzers.ANALYSIS_GENERATIONORDER if target.startswith(kind + '_')), None)
                if kind is None:
                    raise ValueError('Unknown training interval analysis: ' + target)
                function = analyzers.ANALYSES[kind]['FN_GENERATE']
                unavailable = {'depths': 'depth', 'aggTrades': 'aggTrade', 'metrics': 'metric'}
                for argument, marketTarget in unavailable.items():
                    parameter = inspect.signature(function).parameters.get(argument)
                    if parameter is not None and parameter.default is inspect.Parameter.empty:
                        raise ValueError('Training supplies only kline data; ' + target + ' requires ' + marketTarget)
                self._parameters.setdefault(interval, {})[target] = (kind, settings)
                if kind == 'NNA':
                    code = settings['nnCode']
                    if code in blocked:
                        raise ValueError('Training NNA cannot reference the source or output model: ' + code)
                    if path_project is None:
                        raise ValueError('Training NNA dependencies require path_project: ' + code)
                    if code not in self._models:
                        from common.neural_networks.model_store import loadInferenceData
                        from common.neural_networks.inference import createInferenceModel
                        data = loadInferenceData(path_project, code)
                        if data is None:
                            raise ValueError('Training NNA dependency model does not exist: ' + code)
                        self._models[code] = createInferenceModel(data, device = 'cpu')
                    model = self._models[code]
                    if model.getInputs() is not None:
                        if model.getAnalysisScope() != 'interval':
                            raise ValueError('Interval NNA requires interval analysisScope: ' + code)
                        for dependency in model.getInputs():
                            if dependency['source'] == 'combined' or dependency['source'] != 'raw' and dependency.get('intervalID') != interval:
                                raise ValueError('Interval NNA dependencies must use its configured interval: ' + code)
                            require(dependency, model.getNKlines())
            visiting.remove(key)
            visited.add(key)
        for spec in self.inputs:
            require(spec, self.nKlines)
        if self._parameters:
            if not isinstance(self._precisions, dict) or any(type(self._precisions.get(key)) is not int or self._precisions[key] < 0 for key in ('price', 'quantity', 'quote')):
                raise ValueError('Aggregated/analysis training features require actual symbol precisions: price, quantity, quote')
        self._reset()

    def _reset(self):
        self._raw = {'kline': {}}
        self._aggregated = {interval: {'kline': {}, **{code: {} for code in settings}}
                            for interval, settings in self._parameters.items()}
        self._closed = {interval: {} for interval in self._parameters}
        parameters = {interval: {code: settings for code, (_, settings) in values.items()}
                      for interval, values in self._parameters.items()}
        self._engine = _CapturedCombined(self._combined, parameters, self._models, self._combinedLengths) if self._combined else None
        self._inputCaches = {}
        self._timestamp = None

    def _advance(self, timestamp):
        row = self._source.get(timestamp)
        if row is not None:
            self._raw['kline'][timestamp] = row
        # Shared aggregators understand an explicit missing-data minute.
        feed = {timestamp: row if row is not None else (timestamp, timestamp + 59, *constants.DUMMYFRAMES['kline'])}
        deferred, retention = [], {}
        for interval, parameters in self._parameters.items():
            tick = auxiliaries.getNextIntervalTickTimestamp(intervalID = interval, timestamp = timestamp, nTicks = 0)
            container = self._aggregated[interval]
            aggregator_kline(feed, container['kline'], self._closed[interval], timestamp, tick, interval, self._precisions)
            keep = {}
            baseKeep = self.nKlines + 1
            for kind in analyzers.ANALYSIS_GENERATIONORDER:
                for code, (analysisType, settings) in parameters.items():
                    if analysisType != kind:
                        continue
                    if kind == 'NNA':
                        deferred.append((interval, tick, code, settings))
                        continue
                    try:
                        resultKeep, dataKeep = analyzers.analysisGenerator(kind, intervalID = interval, timestamp = tick,
                            precisions = self._precisions, klines = container['kline'], depths = {}, aggTrades = {}, metrics = {},
                            neuralNetworks = self._models, analysisResults = container[code], **settings)
                    except Exception as error:
                        raise ValueError('Training interval analysis failed: ' + str(interval) + '/' + code + ': ' + str(error)) from error
                    keep[code] = max(resultKeep + 1, self.nKlines)
                    baseKeep = max(baseKeep, dataKeep + 1)
            retention[interval] = (keep, baseKeep)
        for interval, tick, code, settings in deferred:
            container = self._aggregated[interval]
            resultKeep, dataKeep = analyzers.analysisGenerator('NNA', intervalID = interval, timestamp = tick,
                klines = container['kline'], neuralNetworks = self._models, analysisResults = container[code],
                rawTimestamp = timestamp, dataRaw = self._raw, dataAggregated = self._aggregated,
                neuralNetworkInputCaches = self._inputCaches.setdefault(interval, {}), **settings)
            retention[interval][0][code] = max(resultKeep + 1, self.nKlines)
            retention[interval] = (retention[interval][0], max(retention[interval][1], dataKeep + 1))
        if self._engine is not None:
            self._engine.advanceBefore(timestamp + 60)
            self._engine.update(timestamp, timestamp + 60, self._raw, self._aggregated)
        # Preserve analyzer recurrence plus all model/dependency feature windows.
        for interval, (keep, baseKeep) in retention.items():
            baseKeep = max(baseKeep, self._required['base'].get(interval, 0) + 1)
            for code, length in self._required['analysis'].get(interval, {}).items():
                keep[code] = max(keep.get(code, 0), length + 1)
            if self._engine is not None:
                baseKeep = max(baseKeep, self._engine.retention['base'].get(interval, 0) + 1)
                for code, length in self._engine.retention['analysis'].get(interval, {}).items():
                    keep[code] = max(keep.get(code, 0), length + 1)
            for code, length in {'kline': baseKeep, **keep}.items():
                history = self._aggregated[interval][code]
                cutoff = getHistoryTimestamp(intervalID = interval, timestamp = timestamp, nTicks = -(length - 1))
                while history and next(iter(history)) < cutoff:
                    del history[next(iter(history))]
            closed = self._closed[interval]
            while len(closed) > baseKeep:
                del closed[next(iter(closed))]
        rawKeep = max([self.nKlines, *(model.getNKlines() for model in self._models.values()),
                       self._engine.retention['raw'] if self._engine is not None else 0])
        cutoff = timestamp - (rawKeep - 1) * 60
        while self._raw['kline'] and next(iter(self._raw['kline'])) < cutoff:
            del self._raw['kline'][next(iter(self._raw['kline']))]
        self._timestamp = timestamp

    def build(self, timestamp):
        """Return [nKlines, inputSize], or None for an unavailable input window."""
        if type(timestamp) is not int or timestamp % 60:
            raise ValueError('Training sample timestamp must be an integer minute openTime')
        if self._first is None or timestamp < self._first:
            return None
        if self._timestamp is not None and timestamp < self._timestamp:
            self._reset()
        start = self._first if self._timestamp is None else self._timestamp + 60
        for minute in range(start, timestamp + 1, 60):
            self._advance(minute)
        if timestamp not in self._source:
            return None
        combined = self._engine.histories if self._engine is not None else {}
        return buildInputTensor(self.inputs, self.nKlines, timestamp, self._raw, self._aggregated, combined)
