"""Bounded immutable analysis histories for sequential optimization groups."""
from collections import OrderedDict
from dataclasses import replace

import torch

from ..simulation.gpu.streaming import StreamingAnalysis


class PreparedStreamingAnalysis(StreamingAnalysis):
    """Streaming kernels over an already validated immutable prepared market."""
    def __init__(self, context, symbol, features, max_bytes):
        self.prepared_state = context.states[symbol]
        super().__init__({symbol: context.precisions[symbol]}, {symbol: features},
            analysis_parameters={symbol: context.analysis_parameters.get(symbol, {})},
            precision=context.precision, device=context.prices.device, max_bytes=max_bytes)

    def _pack_market(self, raw, specs, timestamps):
        from ..simulation.gpu.analysis import _REQUIRED, _TABLE_COLUMNS
        required = {'kline'}
        for feature in specs:
            required.update(_REQUIRED.get(feature.analysis, ('kline',)) if feature.source == 'indicator' else
                            (feature.source,) if feature.source in _TABLE_COLUMNS else ())
        ivp = any(feature.source == 'indicator' and feature.analysis == 'IVP' for feature in specs)
        estimate = len(timestamps) * (sum(_TABLE_COLUMNS[name] for name in required) * 3 + len(specs) + 4) * (
            8 if self.precision == 64 or ivp else 4)
        if estimate > self.max_bytes:
            raise MemoryError('Prepared streaming input exceeds the configured memory budget')
        # PreparedMarket validated timestamp/source/closed rows and owns these
        # tensors throughout the search. Kernels read them without mutation.
        tables = {name: self.prepared_state['tensors'][name].to(
            dtype=torch.float64 if ivp and name == 'kline' else self.dtype) for name in required}
        return tables, {name: self.prepared_state['sources'][name] for name in required}

    def _transfer_market(self, packed):
        return packed


def freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((key, freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


class MarketAnalysisBuilder:
    """Share completed module outputs, never continuation or scheduler state.

    Only one module is prepared at a time. CUDA stream pools and scratch belong
    to that preparation and are released before another analysis group starts.
    NNA retains the established full-history window and inference path.
    """
    def __init__(self, context, raw, *, registry=None, combined=None):
        from ..simulation.gpu.market_input import DenseMarketTable, array_payload
        self.context, self.raw = context, {}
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
        self.cache_limit = context.max_bytes // 8
        self.workspace_limit = context.max_bytes // 4
        self.memory_check = None
        self.hits, self.misses = 0, 0
        self.inference_hits, self.inference_misses = 0, 0
        self._model_versions, self._next_model_version = {}, 0

    def _check(self, should_stop):
        if should_stop is not None and should_stop():
            from .parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
        if self.memory_check is not None:
            self.memory_check()

    @staticmethod
    def _size(output):
        tensors = output if isinstance(output, tuple) else (output,)
        return sum(value.numel() * value.element_size() for value in tensors)

    def _remember(self, key, output, fields=()):
        # An oversized result must not flush otherwise reusable module histories.
        while self.entries and self.nbytes > self.cache_limit:
            removed, previous = self.entries.popitem(last=False)
            self.entry_fields.pop(removed, None)
            self.nbytes -= self._size(previous)
        size = self._size(output)
        if size > self.cache_limit:
            return
        if key in self.entries:
            previous = self.entries.pop(key)
            self.nbytes -= self._size(previous)
            self.entry_fields.pop(key, None)
        while self.entries and self.nbytes + size > self.cache_limit:
            removed, previous = self.entries.popitem(last=False)
            self.entry_fields.pop(removed, None)
            self.nbytes -= self._size(previous)
        if size <= self.cache_limit:
            self.entries[key] = output
            self.entry_fields[key] = fields
            self.nbytes += size

    def _key(self, symbol, feature):
        from ..simulation.gpu.analysis import _TABLE_COLUMNS
        nna = feature.source == 'indicator' and feature.analysis == 'NNA'
        dependencies = (self.context.analysis_parameters.get(symbol, {}),
                        self._prediction_key(symbol, dict(feature.parameters))) if nna else None
        return (symbol, feature.interval, feature.source, feature.analysis,
                freeze(dict(feature.parameters)), feature.closed,
                None if feature.source in (*_TABLE_COLUMNS, 'indicator') else feature.field, freeze(dependencies))

    def _prediction_key(self, symbol, parameters):
        code = parameters.get('nnCode')
        model = self.context.models.get(code)
        if model is None:
            return ('nna_predictions', symbol, None)
        previous = self._model_versions.get(code)
        if previous is None or previous[0] is not model:
            self._next_model_version += 1
            self._model_versions[code] = (model, self._next_model_version)
        inputs = model.getInputs() or ()
        settings = self.context.analysis_parameters.get(symbol, {})
        dependencies = tuple((spec['intervalID'], spec['target'],
                              freeze(settings.get(spec['intervalID'], {}).get(spec['target'])))
                             for spec in inputs if spec['source'] == 'analysis')
        return ('nna_predictions', symbol, code, self._model_versions[code][1],
                str(model.getDevice()), str(self.context.prices.device), self.context.precision,
                model.getNKlines(), freeze(inputs), dependencies)

    def _nna_scores(self, symbol, parameters, should_stop):
        from ..simulation.gpu.nna import precompute_market_nna, precompute_market_nna_predictions
        key = self._prediction_key(symbol, parameters)
        predictions = self.entries.get(key)
        if predictions is not None:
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

    def ordinary(self, features_by_symbol, *, should_stop=None):
        from ..simulation.gpu.streaming import supports_streaming
        outputs = []
        for symbol in self.context.symbols:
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
                    values = self.entries[key]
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
                        scores = self._nna_scores(symbol, dict(feature.parameters), should_stop)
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
                           self.context.prices.new_empty((len(self.context.timestamps), 0)))
        return torch.stack(outputs)

    def build_features(self, features_by_symbol, *, should_stop=None):
        self._check(should_stop)
        if not any(f.source == 'combined' for features in features_by_symbol.values() for f in features):
            return self.ordinary(features_by_symbol, should_stop=should_stop)
        from ..simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from ..simulation.gpu.pipeline import PreparedAnalysis
        owner = self
        class Inputs:
            depth = owner.context.depth
            def prepare(self, raw):
                values = owner.ordinary(engine.inputs_features, should_stop=should_stop)
                return PreparedAnalysis(owner.context.symbols, owner.context.timestamps, owner.context.prices, values)
            def clear(self):
                pass
        # A fresh scheduler for every group preserves deadlines/history isolation.
        engine = CombinedStreamingAnalysis(self.context.precisions, features_by_symbol,
            configuration=self.combined, registry=self.registry, models=self.context.models,
            analysis_parameters=self.context.analysis_parameters, precision=self.context.precision,
            device=self.context.prices.device, max_bytes=self.workspace_limit)
        engine.inputs_features = engine.inputs.features
        engine.inputs.clear()
        engine.inputs = Inputs()
        try:
            return engine.prepare(self.raw, should_stop=should_stop).features
        finally:
            engine.clear()

    def clear(self):
        self.entries.clear()
        self.entry_fields.clear()
        self._model_versions.clear()
        self.nbytes = 0
        self.raw = {}
