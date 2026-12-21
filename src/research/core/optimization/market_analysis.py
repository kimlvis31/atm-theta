"""Bounded immutable histories with explicitly independent CUDA preparation."""
from collections import OrderedDict
from dataclasses import replace
import inspect
import threading

import torch

from ..simulation.gpu.streaming import StreamingAnalysis
from .execution_scope import ExecutionScope


class PreparedStreamingAnalysis(StreamingAnalysis):
    """Streaming kernels over an already validated immutable prepared market."""
    # Search histories normally finish in one parallel batch. Compile the
    # original scalar fallback only when a small continuation actually uses it.
    defer_serial_compile = True

    def __init__(self, context, symbol, features, max_bytes):
        self.prepared_state = context.states[symbol]
        self.prepared_timestamps = context.timestamps
        self.prepared_prices = context.prices[context.symbols.index(symbol)]
        super().__init__({symbol: context.precisions[symbol]}, {symbol: features},
            analysis_parameters={symbol: context.analysis_parameters.get(symbol, {})},
            precision=context.precision, device=context.prices.device, max_bytes=max_bytes,
            engine_precision=inspect.getattr_static(context,'engine_precision',None), workload=getattr(context,'workload',{}))

    def _pack_market(self, raw, specs, timestamps):
        from ..simulation.gpu.analysis import _REQUIRED, _TABLE_COLUMNS
        required = {'kline'}
        for feature in specs:
            required.update(_REQUIRED.get(feature.analysis, ('kline',)) if feature.source == 'indicator' else
                            (feature.source,) if feature.source in _TABLE_COLUMNS else ())
        ivp = any(feature.source == 'indicator' and feature.analysis == 'IVP' for feature in specs)
        estimate = len(timestamps) * (sum(_TABLE_COLUMNS[name] for name in required) * 3 + len(specs) + 4) * (
            8 if self.precision == 64 or self.price_dtype==torch.float64 else 4)
        if estimate > self.max_bytes:
            raise MemoryError('Prepared streaming input exceeds the configured memory budget')
        # PreparedMarket validated timestamp/source/closed rows and owns these
        # tensors throughout the search. Kernels read them without mutation.
        inputs = self.prepared_state['ivp_tensors'] if ivp else self.prepared_state['tensors']
        tables = {name: inputs[name].to(
            dtype=self.price_dtype) for name in required}
        return tables, {name: self.prepared_state['sources'][name] for name in required}

    def _transfer_market(self, packed):
        return packed

    def prepare(self, raw_by_symbol):
        """Use the immutable context's validated grid without repacking a chunk.

        This adapter owns one fresh symbol/module continuation. Market/context
        validation still happens once in prepare_market, before any search.
        """
        from ..simulation.gpu.pipeline import PreparedAnalysis
        if tuple(raw_by_symbol) != self.symbols or self.last_timestamp is not None:
            raise ValueError('Prepared module requires one fresh, matching symbol history')
        symbol = self.symbols[0]
        timestamps = self.prepared_timestamps
        self.first_timestamp = timestamps[0]
        tables,sources = self._pack_market(raw_by_symbol[symbol],self.features[symbol],timestamps)
        prices,features,depth = self._prepare_symbol(symbol,raw_by_symbol[symbol],timestamps,tables,sources,{})
        prices = self.prepared_prices
        self.last_timestamp = timestamps[-1]
        # These are single-symbol views of the exact module-owned buffers.
        # Avoid allocating a second full history merely to add its symbol axis.
        output = PreparedAnalysis(self.symbols,timestamps,prices.unsqueeze(0),features.unsqueeze(0))
        self.depth = depth.unsqueeze(0) if depth is not None else None
        output.depth = self.depth
        return output


def freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((key, freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


class MarketAnalysisBuilder:
    """Share completed module outputs, never continuation or scheduler state.

    Stateful schedulers are never shared. Only completed tensor histories are
    cached; unknown callbacks retain their original sequential execution.
    """
    def __init__(self, context, raw, *, registry=None, combined=None, execution_scope=None):
        from ..simulation.gpu.market_input import DenseMarketTable, array_payload
        from ..simulation.gpu.pipeline import PreparedMarket
        self.context, self.raw = context, {}
        self._batch_context = isinstance(context,PreparedMarket)
        self.dtype = torch.float64 if context.precision==64 else torch.float32
        # Pack the read-only host input once across all parameter groups.
        for symbol, tables in raw.items():
            self.raw[symbol] = {}
            for name, table in tables.items():
                if isinstance(table, DenseMarketTable):
                    self.raw[symbol][name] = table
                else:
                    payload = array_payload(table.values(), name)
                    timestamps = tuple(map(int, payload['timestamps']))
                    self.raw[symbol][name] = DenseMarketTable(timestamps, payload['values'], payload['timestamps'])
        self.registry, self.combined = registry, combined or {}
        self.entries, self.nbytes = OrderedDict(), 0
        self.entry_fields = {}
        self.entry_ready = {}
        self.prediction_rows = {}
        self.callback_rows = {}
        self.cache_limit = context.max_bytes // 8
        self.workspace_limit = context.max_bytes // 4
        self.parallelism = 2 if context.prices.is_cuda else 1
        previous_scope = getattr(context,'execution_scope',None)
        if execution_scope is not None and previous_scope is not None and previous_scope is not execution_scope:
            raise ValueError('Prepared market already belongs to another execution scope.')
        self.execution_scope = (execution_scope or previous_scope or ExecutionScope()) if context.prices.is_cuda else None
        if self.execution_scope is not None:
            if not isinstance(self.execution_scope,ExecutionScope):
                raise TypeError('execution_scope must be an optimization ExecutionScope.')
            context.execution_scope = self.execution_scope
        self._stream_device = context.prices.device
        self._streams = ()
        self._build_ready = None
        self._build_lock = threading.Lock()
        self.memory_check = None
        self.hits, self.misses = 0, 0
        self.inference_hits, self.inference_misses = 0, 0
        self._prefetched_predictions = set()
        self._model_versions, self._next_model_version = {}, 0
        self.combined_hits, self.combined_misses = 0, 0
        self.combined_inference_hits, self.combined_inference_misses = 0, 0

    @staticmethod
    def model_cache_safe(model):
        from common.neural_networks.inference import _InferenceModel, _Model
        from ..simulation.nna_inference import ResearchInferenceModel
        from ..simulation.nna_fp8 import FP8Model, _FP8Linear
        marker = getattr(model, 'optimization_cache_safe', None)
        if marker is True:
            return True
        if marker is False or type(model) not in (_InferenceModel,ResearchInferenceModel) or any(
                name in vars(model) for name in ('forward','getInputs','getDevice','getNKlines','getAnalysisScope','getMinInterval')):
            return False
        weights = getattr(model,'_InferenceModel__model',None)
        allowed = (_Model,FP8Model) if type(model) is ResearchInferenceModel else (_Model,)
        if type(weights) not in allowed:
            return False
        known_modules = (_Model,FP8Model,_FP8Linear,torch.nn.Linear,torch.nn.Conv1d,torch.nn.RNN)
        hooks = torch.nn.modules.module
        return (not hooks._global_forward_hooks and not hooks._global_forward_pre_hooks and
                all(type(module) in known_modules and not module.training and 'forward' not in vars(module) and
                    not module._forward_hooks and not module._forward_pre_hooks for module in weights.modules()) and
                all(not value.is_inference() for value in weights.state_dict(keep_vars=True).values()))

    def overlap_safe(self, features_by_symbol):
        from ..simulation.gpu.streaming import supports_streaming
        for symbol, features in features_by_symbol.items():
            for feature in features:
                if feature.source == 'combined':
                    if self._combined_key(symbol, features) is None:
                        return False
                elif feature.source == 'indicator' and feature.analysis == 'NNA':
                    if not self.model_cache_safe(self.context.models.get(dict(feature.parameters).get('nnCode'))):
                        return False
                elif not supports_streaming({symbol:(feature,)}, precision=self.context.precision):
                    return False
        return True

    def _cached(self, key):
        value = self.entries.get(key)
        if value is not None:
            ready = self.entry_ready.get(key)
            if ready is not None:
                from ..simulation.gpu.streaming_work import record_tensors
                stream = torch.cuda.current_stream(self.context.prices.device)
                stream.wait_event(ready)
                record_tensors(value,stream)
            self.entries.move_to_end(key)
        return value

    def _check(self, should_stop):
        if should_stop is not None and should_stop():
            from .parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
        if self.memory_check is not None:
            self.memory_check()

    def _preparation_streams(self):
        if self.context.prices.device != self._stream_device:
            raise ValueError('Prepared analysis cannot change its CUDA price device.')
        if not self._streams:
            self._streams = self.execution_scope.streams('preparation',self,self._stream_device)
        return self._streams

    @staticmethod
    def _size(output):
        tensors = output if isinstance(output, tuple) else (output,)
        return sum(value.numel() * value.element_size() for value in tensors)

    def _remember(self, key, output, fields=()):
        # An oversized result must not flush otherwise reusable module histories.
        while self.entries and self.nbytes > self.cache_limit:
            removed, previous = self.entries.popitem(last=False)
            self.entry_fields.pop(removed, None)
            self.entry_ready.pop(removed, None)
            self.prediction_rows.pop(removed, None)
            self.callback_rows.pop(removed, None)
            self.nbytes -= self._size(previous)
        size = self._size(output)
        if size > self.cache_limit:
            return
        if key in self.entries:
            previous = self.entries.pop(key)
            self.nbytes -= self._size(previous)
            self.entry_fields.pop(key, None)
            self.entry_ready.pop(key, None)
            self.prediction_rows.pop(key, None)
            self.callback_rows.pop(key, None)
        while self.entries and self.nbytes + size > self.cache_limit:
            removed, previous = self.entries.popitem(last=False)
            self.entry_fields.pop(removed, None)
            self.entry_ready.pop(removed, None)
            self.prediction_rows.pop(removed, None)
            self.callback_rows.pop(removed, None)
            self.nbytes -= self._size(previous)
        if size <= self.cache_limit:
            self.entries[key] = output
            self.entry_fields[key] = fields
            self.nbytes += size
            if self.context.prices.is_cuda:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.context.prices.device))
                self.entry_ready[key] = ready

    def _key(self, symbol, feature):
        from ..simulation.gpu.analysis import _TABLE_COLUMNS
        nna = feature.source == 'indicator' and feature.analysis == 'NNA'
        dependencies = self._prediction_key(symbol,self._nna_parameters(feature)) if nna else None
        return (symbol, feature.interval, feature.source, feature.analysis,
                freeze(dict(feature.parameters)), feature.closed,
                None if feature.source in (*_TABLE_COLUMNS, 'indicator') else feature.field,
                freeze(dependencies), feature.linearized)

    def _nna_parameters(self, feature):
        parameters = dict(feature.parameters)
        model = self.context.models.get(parameters.get('nnCode'))
        if model is not None and model.getInputs() is None:
            parameters['_legacy_interval'] = feature.interval
        return parameters

    def _prediction_key(self, symbol, parameters):
        code = parameters.get('nnCode')
        model = self.context.models.get(code)
        if model is None:
            return ('nna_predictions', symbol, None)
        weights = getattr(model, '_InferenceModel__model', None)
        snapshot = tuple((name,value,None if value.is_inference() else value._version)
                         for name,value in weights.state_dict(keep_vars=True).items()) if weights is not None else ()
        revision = freeze(getattr(model,'optimization_cache_version',None))
        previous = self._model_versions.get(code)
        same = (previous is not None and previous[0] is model and previous[3] == revision and
                len(previous[2]) == len(snapshot) and all(version is not None and
                    old[0] == name and old[1] is value and old[2] == version
                    for old,(name,value,version) in zip(previous[2],snapshot)))
        if not same:
            self._next_model_version += 1
            self._model_versions[code] = (model,self._next_model_version,snapshot,revision)
        inputs = model.getInputs() or ()
        settings = self.context.analysis_parameters.get(symbol, {})
        dependencies = tuple((spec['intervalID'], spec['target'],
                              freeze(settings.get(spec['intervalID'], {}).get(spec['target'])))
                             for spec in inputs if spec['source'] == 'analysis')
        return ('nna_predictions', symbol, code, self._model_versions[code][1], revision,
                str(model.getDevice()), str(self.context.prices.device), self.context.precision,
                model.getNKlines(), freeze(inputs), dependencies,parameters.get('_legacy_interval'),
                tuple(vars(model).get(name) for name in ('inference_precision','inference_dtype',
                                                        '_input_compute_dtype','_research_input_size')))

    def _nna_scores(self, symbol, parameters, should_stop):
        from ..simulation.gpu.nna import precompute_market_nna, precompute_market_nna_predictions
        key = self._prediction_key(symbol, parameters)
        predictions = self._cached(key)
        if predictions is not None:
            if key in self._prefetched_predictions:
                self._prefetched_predictions.remove(key)
                self.inference_misses += 1
            else:
                self.inference_hits += 1
            self.entries.move_to_end(key)
        elif len(self.context.timestamps) * 5 <= self.cache_limit:
            self.inference_misses += 1
            predictions = precompute_market_nna_predictions(self.context, symbol, parameters, should_stop=should_stop)
            self._check(should_stop)
            self._remember(key, predictions)
        else:
            self.inference_misses += 1
        return precompute_market_nna(self.context, symbol, parameters, should_stop=should_stop,
                                     predictions=predictions)['NNA']

    def _prefetch_nna(self, features_by_symbol, *, should_stop=None):
        """Warm independent prediction misses within the existing cache cap."""
        if not self._batch_context:
            return
        from ..simulation.gpu.nna import precompute_market_nna_predictions_many
        self._prefetched_predictions.intersection_update(self.entries)
        available = min(self.cache_limit - self.nbytes, self.context.max_bytes // 2)
        selected, seen, reserved = [], set(), 0
        for symbol, features in features_by_symbol.items():
            for feature in features:
                self._check(should_stop)
                if feature.source != 'indicator' or feature.analysis != 'NNA':
                    continue
                output_key = self._key(symbol, feature)
                if output_key in self.entries and feature.field in self.entry_fields[output_key]:
                    continue
                parameters = self._nna_parameters(feature)
                key = self._prediction_key(symbol, parameters)
                if key in seen or key in self.entries:
                    continue
                seen.add(key)
                model = self.context.models.get(parameters.get('nnCode'))
                size = len(self.context.timestamps) * (6 if model is not None and model.getInputs() is None else 5)
                if reserved + size > available:
                    continue
                selected.append((key, symbol, parameters))
                reserved += size
        if selected:
            predicted = precompute_market_nna_predictions_many(self.context,
                [(symbol, parameters) for _, symbol, parameters in selected], should_stop=should_stop)
            self._check(should_stop)
            for (key, _, _), result in zip(selected, predicted):
                self._remember(key, result)
                if key in self.entries:
                    self._prefetched_predictions.add(key)

    def _ordinary_serial(self, features_by_symbol, *, should_stop=None, symbols=None):
        from ..simulation.gpu.streaming import supports_streaming
        from ..simulation.gpu.indicator_batch import BATCH_CODES
        outputs = []
        for symbol in self.context.symbols if symbols is None else symbols:
            features = features_by_symbol[symbol]
            # Collect all requested fields before preparing a module, preserving
            # declaration order. Combined dependencies explicitly request every
            # field required by their immutable GPURow history contract.
            requested = {}
            for index, feature in enumerate(features):
                group = requested.setdefault(self._key(symbol, feature), [feature, [], []])
                fields = group[1]
                if feature.field not in fields:
                    fields.append(feature.field)
                group[2].append((index, feature.field))
            columns = [None] * len(features)
            for key, (feature, requested_fields, destinations) in requested.items():
                self._check(should_stop)
                nna = feature.source == 'indicator' and feature.analysis == 'NNA'
                fields = tuple(requested_fields)
                if key in self.entries and all(field in self.entry_fields[key] for field in fields):
                    self.hits += 1
                    values = self._cached(key)
                    fields = self.entry_fields[key]
                    self.entries.move_to_end(key)
                else:
                    self.misses += 1
                    # Preserve fields requested by earlier groups when extending
                    # a module history. Field order is explicitly mapped below.
                    fields = self.entry_fields.get(key, ()) + tuple(
                        field for field in fields if field not in self.entry_fields.get(key, ()))
                    selected = tuple(replace(feature, name='_optimization_' + str(index), field=field)
                                     for index, field in enumerate(fields))
                    if nna:
                        # Keep the exact model batching and score path unchanged.
                        scores = self._nna_scores(symbol,self._nna_parameters(feature),should_stop)
                        if feature.closed and feature.interval != 0:
                            state = self.context.states[symbol]
                            closes = state['closes'][feature.interval]
                            if not len(closes):
                                scores = torch.full_like(scores, float('nan'))
                            else:
                                completed = torch.searchsorted(closes, state['decision'], right=True) - 1
                                raw_indices = torch.searchsorted(state['decision'], closes)
                                scores = scores[raw_indices[completed.clamp(min=0)]].masked_fill(completed < 0, float('nan'))
                        values = scores[:, None].expand(-1, len(fields))
                    elif (self._batch_context and feature.source=='indicator' and
                          (feature.analysis in BATCH_CODES or feature.analysis=='IVP') and
                          (feature.closed or feature.interval==0)):
                        from copy import copy
                        single = copy(self.context)
                        single.symbols = (symbol,)
                        index = self.context.symbols.index(symbol)
                        single.prices = self.context.prices[index:index+1]
                        values = single.build_features({symbol:selected}, should_stop=should_stop)[0]
                    elif supports_streaming({symbol: selected}, precision=self.context.precision):
                        engine = PreparedStreamingAnalysis(self.context, symbol, selected, self.workspace_limit)
                        try:
                            values = engine.prepare({symbol: self.raw[symbol]}).features[0]
                        finally:
                            engine.clear()
                    else:
                        from copy import copy
                        # Custom full-history plugins retain their original ABI.
                        single = copy(self.context)
                        single.symbols = (symbol,)
                        index = self.context.symbols.index(symbol)
                        single.prices = self.context.prices[index:index+1]
                        values = single.build_features({symbol: selected}, should_stop=should_stop)[0]
                    self._check(should_stop)
                    # A narrow view can retain a much wider backing allocation.
                    # Materialize compact storage only when ownership is wider
                    # than the requested output; the normal selected-feature
                    # stack already owns exactly this allocation.
                    if values.untyped_storage().nbytes() != values.numel() * values.element_size():
                        values = values.clone(memory_format=torch.contiguous_format)
                    self._remember(key, values, fields)
                for index, field in destinations:
                    columns[index] = values[:, fields.index(field)]
            outputs.append(torch.stack(columns, dim=-1) if columns else
                           torch.empty((len(self.context.timestamps),0),dtype=self.dtype,device=self.context.prices.device))
        return torch.stack(outputs)

    def _prefetch_forming(self, features_by_symbol, *, should_stop=None):
        if not self._batch_context:
            return
        symbols = tuple(features_by_symbol)
        from ..simulation.gpu.indicator_batch import BATCH_CODES
        forming, destinations = {}, {}
        for symbol in symbols:
            selected = []
            for feature in features_by_symbol[symbol]:
                if (feature.source!='indicator' or (feature.analysis not in BATCH_CODES and feature.analysis!='IVP') or
                        feature.closed or feature.interval==0):
                    continue
                key = self._key(symbol,feature)
                if key in self.entries and feature.field in self.entry_fields[key]:
                    continue
                destination = destinations.setdefault(key,[])
                if not any(item[2]==feature.field for item in destination):
                    destination.append((symbol,len(selected),feature.field))
                    selected.append(feature)
            if selected:
                forming[symbol] = tuple(selected)
        if forming:
            values = self.context._forming_indicators(forming,should_stop)
            for key, locations in destinations.items():
                if all((symbol,index) in values for symbol,index,_ in locations):
                    self._remember(key,torch.stack([values[symbol,index] for symbol,index,_ in locations],dim=-1),
                                   tuple(field for _,_,field in locations))

    def ordinary(self, features_by_symbol, *, should_stop=None, symbols=None):
        symbols = self.context.symbols if symbols is None else symbols
        if self._batch_context:
            self.context.prefetch_indicators(((features_by_symbol,self.context.analysis_parameters),),
                                             should_stop=should_stop)
        self._prefetch_forming({symbol:features_by_symbol[symbol] for symbol in symbols},should_stop=should_stop)
        self._prefetch_nna({symbol:features_by_symbol[symbol] for symbol in symbols},should_stop=should_stop)
        if self.parallelism < 2 or not self.overlap_safe(features_by_symbol):
            return self._ordinary_serial(features_by_symbol, should_stop=should_stop, symbols=symbols)
        from ..simulation.gpu.streaming_work import record_tensors
        jobs = []
        columns = {symbol:[None]*len(features_by_symbol[symbol]) for symbol in symbols}
        for symbol in symbols:
            grouped = {}
            for index, feature in enumerate(features_by_symbol[symbol]):
                grouped.setdefault(self._key(symbol, feature), []).append((index,feature))
            jobs.extend((symbol, group) for group in grouped.values())
        if len(jobs) < 2:
            return self._ordinary_serial(features_by_symbol, should_stop=should_stop, symbols=symbols)
        caller = torch.cuda.current_stream(self.context.prices.device)
        streams = self._preparation_streams()[:self.parallelism]
        try:
            for stream in streams:
                stream.wait_stream(caller)
                record_tensors(self.context.states, stream)
            for index, (symbol, group) in enumerate(jobs):
                self._check(should_stop)
                with torch.cuda.stream(streams[index % len(streams)]):
                    values = self._ordinary_serial({symbol:tuple(feature for _,feature in group)},
                        should_stop=should_stop, symbols=(symbol,))[0]
                    for column, (destination, _) in enumerate(group):
                        columns[symbol][destination] = values[:,column]
            for stream in streams:
                caller.wait_stream(stream)
            record_tensors(columns, caller)
            return torch.stack([torch.stack(columns[symbol],dim=-1) if columns[symbol] else
                torch.empty((len(self.context.timestamps),0),dtype=self.dtype,device=self.context.prices.device) for symbol in symbols])
        except BaseException as error:
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error, 'add_note'):
                        error.add_note('Analysis stream cleanup failed: '+str(cleanup_error))
            raise

    def _combined_plan(self, symbol, features, prediction_code=None):
        configuration = self.combined.get(symbol, {})
        # Skipping even an unrequested stateful callback could change its next
        # invocation. Only explicitly pure configurations may bypass scheduling.
        for settings in configuration.values():
            if settings.get('analysisType') == 'NNA':
                if not self.model_cache_safe(self.context.models.get(settings.get('nnCode'))):
                    return None, configuration
            else:
                descriptor = self.registry.combined.get(settings.get('analysisType')) if self.registry is not None else None
                if descriptor is None or getattr(descriptor.generate, 'optimization_cache_safe', False) is not True:
                    return None, configuration
        selected, visiting = {}, set()
        def dependency_key(dependency):
            source, target = dependency['source'], dependency['target']
            if source == 'combined':
                return module_key(target)
            settings = self.context.analysis_parameters.get(symbol, {})
            return (freeze(dependency), freeze(settings.get(dependency.get('intervalID'), {}).get(target))
                    if source == 'analysis' else None)
        def module_key(code):
            if code in visiting or code not in configuration:
                raise ValueError('Invalid combined dependency graph')
            visiting.add(code)
            settings = configuration[code]
            selected[code] = settings
            if settings.get('analysisType') == 'NNA':
                model = self.context.models[settings['nnCode']]
                identity = self._prediction_key(symbol, {'nnCode':settings['nnCode']})
                dependencies = model.getInputs()
                cadence = model.getMinInterval()
            else:
                descriptor = self.registry.combined[settings['analysisType']]
                callback = descriptor.generate
                # Opt-in promises referential transparency for fixed inputs.
                # A producer/model owner must advance its cache version when
                # changing any state not described by the declared dependencies.
                identity = (callback,descriptor.fields,freeze(getattr(callback,'optimization_cache_version',None)))
                dependencies, cadence = settings.get('dependencies',()), settings.get('minInterval',0)
            score_settings = {name:value for name,value in settings.items()
                              if code != prediction_code or name not in ('alpha','beta')}
            key = (code,freeze(score_settings),identity,cadence,tuple(dependency_key(item) for item in dependencies))
            visiting.remove(code)
            return key
        try:
            requested = tuple((feature.analysis, feature.field, feature.closed) for feature in features if feature.source == 'combined')
            key = ('combined_history',symbol,requested,tuple(module_key(code) for code in dict.fromkeys(item[0] for item in requested)))
            hash(key)
        except (KeyError, TypeError, ValueError):
            return None, configuration
        return key, {code:settings for code,settings in configuration.items() if code in selected}

    def _combined_key(self, symbol, features):
        return self._combined_plan(symbol, features)[0]

    def _combined_predictions(self, key, timestamp, output=None):
        if key is None:
            return None
        key = ('combined_predictions',key)
        cached = self._cached(key)
        rows = self.prediction_rows.get(key,{})
        if output is None:
            if cached is not None and timestamp in rows:
                row = rows[timestamp]
                self.combined_inference_hits += 1
                return tuple(value[row:row+1] for value in cached)
            self.combined_inference_misses += 1
            return None
        if cached is None:
            capacity = 2*len(self.context.timestamps)+1
            if capacity*5 > self.cache_limit:
                return
            cached = (torch.empty((capacity,1),dtype=torch.float32,device=self.context.prices.device),
                      torch.empty(capacity,dtype=torch.uint8,device=self.context.prices.device))
            self._remember(key,cached)
            if key not in self.entries:
                return
            rows = self.prediction_rows[key] = {}
        if timestamp in rows or len(rows)>=len(cached[0]):
            return
        row = len(rows)
        for target, value in zip(cached, output):
            target[row:row+1].copy_(value)
        rows[timestamp] = row
        if self.context.prices.is_cuda:
            self.entry_ready[key].record(torch.cuda.current_stream(self.context.prices.device))

    def _combined_callback(self, key, fields, timestamp, output=None):
        if key is None:
            return None
        key = ('combined_callback',key)
        cached = self._cached(key)
        rows = self.callback_rows.get(key,{})
        if output is None:
            if cached is None or timestamp not in rows:
                return None
            row, present = rows[timestamp]
            return {field:cached[row,index] if present[index] else None for index,field in enumerate(fields)}
        if cached is None:
            capacity = 2*len(self.context.timestamps)+1
            if capacity*len(fields)*(8 if self.dtype==torch.float64 else 4) > self.cache_limit:
                return
            cached = torch.empty((capacity,len(fields)),dtype=self.dtype,device=self.context.prices.device)
            self._remember(key,cached,fields)
            if key not in self.entries:
                return
            rows = self.callback_rows[key] = {}
        if timestamp in rows or len(rows) >= len(cached):
            return
        row = len(rows)
        present = tuple(output[field] is not None for field in fields)
        for index,field in enumerate(fields):
            cached[row,index] = output[field] if present[index] else float('nan')
        rows[timestamp] = row,present
        if self.context.prices.is_cuda:
            self.entry_ready[key].record(torch.cuda.current_stream(self.context.prices.device))

    def prefetch(self, groups, *, should_stop=None):
        """Warm only immutable indicator caches for a negotiated search window."""
        if not self._build_lock.acquire(blocking=False):
            raise RuntimeError('Prepared analysis cannot prefetch during an active build.')
        try:
            self._check(should_stop)
            if not self._batch_context:
                return
            if self.context.prices.device != self._stream_device:
                raise ValueError('Prepared analysis cannot change its price device.')
            caller = torch.cuda.current_stream(self._stream_device) if self.context.prices.is_cuda else None
            if caller is not None and self._build_ready is not None:
                caller.wait_event(self._build_ready)
            from contextlib import nullcontext
            try:
                with self.execution_scope.use('preparation',self,self._stream_device) if self.execution_scope is not None else nullcontext():
                    groups = tuple(groups)
                    self.context.prefetch_indicators(groups, should_stop=should_stop)
                    forming = {}
                    for features_by_symbol,_ in groups:
                        for symbol,features in features_by_symbol.items():
                            forming.setdefault(symbol,[]).extend(features)
                    self._prefetch_forming(forming,should_stop=should_stop)
                    # Candidate groups may carry different NNA dependency
                    # parameters. Predict only in ordinary(), after the actual
                    # group's settings have become the context's active mapping.
            except BaseException as error:
                if caller is not None:
                    try:
                        caller.synchronize()
                    except Exception as cleanup_error:
                        if hasattr(error,'add_note'):
                            error.add_note('Analysis prefetch cleanup failed: '+str(cleanup_error))
                raise
            if caller is not None:
                if self._build_ready is None:
                    self._build_ready = torch.cuda.Event()
                self._build_ready.record(caller)
            self._check(should_stop)
        finally:
            self._build_lock.release()

    def build_features(self, features_by_symbol, *, should_stop=None):
        if not self._build_lock.acquire(blocking=False):
            raise RuntimeError('Prepared analysis cannot build concurrent or recursive calls.')
        try:
            if self.context.prices.device != self._stream_device:
                raise ValueError('Prepared analysis cannot change its price device.')
            caller = torch.cuda.current_stream(self._stream_device) if self.context.prices.is_cuda else None
            if caller is not None and self._build_ready is not None:
                caller.wait_event(self._build_ready)
            try:
                from contextlib import nullcontext
                with self.execution_scope.use('preparation',self,self._stream_device) if self.execution_scope is not None else nullcontext():
                    output = self._build_features(features_by_symbol,should_stop=should_stop)
            except BaseException as error:
                if caller is not None:
                    try:
                        caller.synchronize()
                    except Exception as cleanup_error:
                        if hasattr(error,'add_note'):
                            error.add_note('Analysis caller stream cleanup failed: '+str(cleanup_error))
                raise
            if caller is not None:
                if self._build_ready is None:
                    self._build_ready = torch.cuda.Event()
                self._build_ready.record(caller)
            return output
        finally:
            self._build_lock.release()

    def _build_features(self, features_by_symbol, *, should_stop=None):
        self._check(should_stop)
        if not any(f.source == 'combined' for features in features_by_symbol.values() for f in features):
            return self.ordinary(features_by_symbol, should_stop=should_stop)
        plans = {symbol:self._combined_plan(symbol, features_by_symbol[symbol]) for symbol in self.context.symbols}
        if any(key is None for key, _ in plans.values()):
            return self._combined_uncached(features_by_symbol, should_stop=should_stop)
        ordinary = {symbol:tuple(feature for feature in features_by_symbol[symbol] if feature.source != 'combined')
                    for symbol in self.context.symbols}
        values = self.ordinary(ordinary, should_stop=should_stop)
        combined, missing, configurations = {}, {}, {}
        for symbol, (key, configuration) in plans.items():
            selected = tuple(feature for feature in features_by_symbol[symbol] if feature.source == 'combined')
            cached = self._cached(key)
            if cached is not None:
                self.combined_hits += 1
                combined[symbol] = cached
            elif selected:
                self.combined_misses += 1
                missing[symbol], configurations[symbol] = selected, configuration
            else:
                combined[symbol] = torch.empty((len(self.context.timestamps),0),dtype=self.dtype,device=self.context.prices.device)
        if missing:
            prepared = self._combined_uncached(missing, configuration=configurations, should_stop=should_stop)
            for index, symbol in enumerate(missing):
                self._check(should_stop)
                compact = prepared[index].clone(memory_format=torch.contiguous_format)
                self._remember(plans[symbol][0], compact)
                combined[symbol] = compact
        outputs = []
        for index, symbol in enumerate(self.context.symbols):
            direct, derived, columns = 0, 0, []
            for feature in features_by_symbol[symbol]:
                if feature.source == 'combined':
                    columns.append(combined[symbol][:,derived]); derived += 1
                else:
                    columns.append(values[index,:,direct]); direct += 1
            outputs.append(torch.stack(columns,dim=-1))
        return torch.stack(outputs)

    def _combined_uncached(self, features_by_symbol, *, configuration=None, should_stop=None):
        from ..simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from ..simulation.gpu.pipeline import PreparedAnalysis
        owner = self
        symbols = tuple(features_by_symbol)
        indices = [self.context.symbols.index(symbol) for symbol in symbols]
        prices = self.context.prices if symbols == self.context.symbols else self.context.prices[indices]
        from ..simulation.gpu.strategy_registry import FeatureSpec
        prediction_keys, callback_keys, callback_fields = {}, {}, {}
        active = self.combined if configuration is None else configuration
        for symbol in symbols:
            for code, settings in active.get(symbol,{}).items():
                feature = FeatureSpec('cache',0,'combined','NNA',code)
                token, _ = self._combined_plan(symbol,(feature,))
                if settings.get('analysisType') == 'NNA':
                    prediction_keys[symbol,code] = self._combined_plan(symbol,(feature,),prediction_code=code)[0]
                    callback_fields[symbol,code] = ('NNA',)
                else:
                    callback_fields[symbol,code] = self.registry.combined[settings['analysisType']].fields
                callback_keys[symbol,code] = token
        def prediction_cache(symbol,code,timestamp,output=None):
            return self._combined_predictions(prediction_keys.get((symbol,code)),timestamp,output)
        def callback_cache(symbol,code,timestamp,output=None):
            return self._combined_callback(callback_keys.get((symbol,code)),callback_fields[symbol,code],timestamp,output)
        class Inputs:
            depth = owner.context.depth
            def prepare(self, raw):
                values = owner.ordinary(engine.inputs_features, should_stop=should_stop, symbols=symbols)
                return PreparedAnalysis(symbols, owner.context.timestamps, prices, values)
            def clear(self):
                pass
        # A fresh scheduler for every group preserves deadlines/history isolation.
        parallelism = self.parallelism if all(value is not None for value in callback_keys.values()) else 1
        engine = CombinedStreamingAnalysis({symbol:self.context.precisions[symbol] for symbol in symbols}, features_by_symbol,
            configuration=self.combined if configuration is None else configuration, registry=self.registry, models=self.context.models,
            analysis_parameters=self.context.analysis_parameters, precision=self.context.precision,
            device=self.context.prices.device, max_bytes=self.workspace_limit,
            engine_precision=inspect.getattr_static(self.context,'engine_precision',None), workload=getattr(self.context,'workload',{}),
            prediction_cache=prediction_cache,callback_cache=callback_cache,
            parallelism=parallelism,streams=self._preparation_streams() if parallelism>1 else None)
        engine.inputs_features = engine.inputs.features
        engine.inputs.clear()
        engine.inputs = Inputs()
        try:
            return engine.prepare({symbol:self.raw[symbol] for symbol in symbols}, should_stop=should_stop).features
        finally:
            engine.clear()

    def clear(self):
        self.entries.clear()
        self._prefetched_predictions.clear()
        self.entry_fields.clear()
        self.entry_ready.clear()
        self.prediction_rows.clear()
        self.callback_rows.clear()
        self._model_versions.clear()
        self.nbytes = 0
        self.raw = {}
