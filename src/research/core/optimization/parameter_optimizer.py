"""Bounded finite-difference parameter search, independent of the Research CLI.

The search follows TEFFPSeeker's rounded central differences, bias-corrected
moment/velocity updates, guided repopulation, and score-improvement stopping.
Only candidate parameters and scalar scores are retained. Simulation history is
shared within each analysis-parameter group, never expanded across candidates.
"""
from collections import deque
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import math
import threading

import torch

from ..simulation.gpu.precision import (resolve_precision,require_precision,resolve_precision_groups,
    announce_precision_adjustments)


@dataclass(frozen = True)
class ParameterSpec:
    name: str
    minimum: float
    maximum: float
    decimals: int = 4
    fixed: float | None = None
    kind: str = 'strategy'
    scope: str = 'shared'


class ParameterSpace:
    """Ordered flat parameters; scope is 'shared' or an explicit symbol name."""
    def __init__(self, specs, symbols, *, strategy_parameters=None):
        self.specs = tuple(specs)
        self.symbols = tuple(symbols)
        if not self.specs or not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError('Nonempty parameter specifications and unique symbols are required.')
        if any(not isinstance(s, str) or not s or s == 'shared' for s in self.symbols):
            raise ValueError('Symbols must be nonempty strings; shared is reserved.')
        self.strategy_parameters = None
        if strategy_parameters is not None:
            if not isinstance(strategy_parameters, Mapping) or set(strategy_parameters) != set(self.symbols):
                raise ValueError('Mixed strategy parameters must name every ordered symbol')
            self.strategy_parameters = {symbol: tuple(strategy_parameters[symbol]) for symbol in self.symbols}
            if any(not names or len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names)
                   for names in self.strategy_parameters.values()):
                raise ValueError('Each mixed strategy requires unique nonempty parameter names')
        self.minimum, self.maximum, self.factors, self.fixed = [], [], [], []
        self.indices = {}
        scopes = {}
        for index, spec in enumerate(self.specs):
            if not isinstance(spec, ParameterSpec) or not isinstance(spec.name, str) or not spec.name:
                raise ValueError('Each parameter must have a nonempty name.')
            if spec.kind not in ('strategy', 'analysis') or spec.scope not in ('shared', *self.symbols):
                raise ValueError('Parameter kind must be strategy/analysis and scope must name a symbol or shared.')
            if type(spec.decimals) is not int or not 0 <= spec.decimals <= 12:
                raise ValueError('Parameter decimals must be an integer from 0 to 12.')
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (spec.minimum, spec.maximum)):
                raise ValueError('Parameter bounds must be finite numbers.')
            factor = 10.0 ** spec.decimals
            lower = math.ceil(spec.minimum * factor) / factor
            upper = math.floor(spec.maximum * factor) / factor
            if lower > upper:
                raise ValueError(f'Parameter {spec.name!r} has no rounded values within its bounds.')
            fixed = spec.fixed
            if fixed is not None:
                if type(fixed) not in (int, float) or not math.isfinite(fixed) or not spec.minimum <= fixed <= spec.maximum:
                    raise ValueError(f'Fixed parameter {spec.name!r} must be finite and within its bounds.')
                fixed = round(fixed, spec.decimals)
                if not lower <= fixed <= upper:
                    raise ValueError(f'Rounded fixed parameter {spec.name!r} is outside its bounds.')
            elif lower == upper:
                fixed = lower
            key = (spec.kind, spec.name, spec.scope)
            if key in self.indices:
                raise ValueError(f'Duplicate parameter specification: {key}')
            self.indices[key] = index
            scopes.setdefault((spec.kind, spec.name), set()).add(spec.scope)
            self.minimum.append(lower)
            self.maximum.append(upper)
            self.factors.append(factor)
            self.fixed.append(fixed)
        for key, selected in scopes.items():
            if self.strategy_parameters is not None:
                if key[0] == 'strategy':
                    owners = {symbol for symbol, names in self.strategy_parameters.items() if key[1] in names}
                    if not owners or selected != {'shared'} and selected != owners:
                        raise ValueError(f'Mixed strategy parameter {key[1]!r} must select exactly its owning symbols or shared')
                elif 'shared' in selected and selected != {'shared'}:
                    raise ValueError(f'Analysis parameter {key[1]!r} cannot mix shared and symbol scopes')
            elif selected != {'shared'} and selected != set(self.symbols):
                raise ValueError(f'Parameter {key} must be shared or specify every symbol independently.')
        if self.strategy_parameters is not None:
            for symbol, names in self.strategy_parameters.items():
                for name in names:
                    if ('strategy', name, 'shared') not in self.indices and ('strategy', name, symbol) not in self.indices:
                        raise ValueError(f'Missing strategy parameter {name!r} for {symbol}')

    def decode(self, values):
        """Return {kind: {scope: {name: value}}}, retaining shared parameters."""
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().tolist()
        if len(values) != len(self.specs):
            raise ValueError('Parameter row has the wrong number of values.')
        result = {'strategy': {}, 'analysis': {}}
        for spec, value in zip(self.specs, values):
            result[spec.kind].setdefault(spec.scope, {})[spec.name] = round(float(value), spec.decimals)
        return result

    def for_symbols(self, values, kind):
        parameters = self.decode(values)[kind]
        result = {symbol: {**parameters.get('shared', {}), **parameters.get(symbol, {})} for symbol in self.symbols}
        if kind == 'strategy' and self.strategy_parameters is not None:
            result = {symbol: {name: values[name] for name in self.strategy_parameters[symbol]}
                      for symbol, values in result.items()}
        return result

    def strategy_tensor(self, candidates, names):
        indices = []
        for symbol in self.symbols:
            row = []
            for name in names[symbol] if isinstance(names, Mapping) else names:
                key = ('strategy', name, 'shared')
                if key not in self.indices:
                    key = ('strategy', name, symbol)
                if key not in self.indices:
                    raise ValueError(f'Missing strategy parameter {name!r} for {symbol}.')
                row.append(self.indices[key])
            indices.append(row)
        if all(row == indices[0] for row in indices):
            return candidates[:, indices[0]].contiguous()
        if any(len(row) != len(indices[0]) for row in indices):
            width = max(map(len, indices))
            output = candidates.new_zeros((len(candidates), len(self.symbols), width))
            for index, row in enumerate(indices):
                output[:, index, :len(row)] = candidates[:, row]
            return output
        return candidates[:, indices].contiguous()


@dataclass(frozen = True)
class ScoreConfig:
    mode: str = 'FINALBALANCE'
    max_drawdown: float = 1.0
    growth_weight: float = 1.0
    growth_scale: float = 1e5
    volatility_weight: float = 1.0
    volatility_scale: float = 0.1
    volume_weight: float = 1.0
    volume_scale: float = 1.0

    def __post_init__(self):
        if self.mode not in ('FINALBALANCE', 'GROWTHRATE', 'VOLATILITY', 'SHARPERATIO'):
            raise ValueError('Unsupported optimization scoring mode.')
        if not math.isfinite(self.max_drawdown) or not 0 <= self.max_drawdown <= 1:
            raise ValueError('max_drawdown must be in [0, 1].')
        for name in ('growth_weight', 'growth_scale', 'volatility_weight', 'volatility_scale',
                      'volume_weight', 'volume_scale'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative.')


def score_results(result, initial_balance = 1000.0, config = None):
    """TEFFPSeeker scores with invalid candidates marked as negative infinity."""
    config = config or ScoreConfig()
    if not math.isfinite(initial_balance) or initial_balance <= 0:
        raise ValueError('initial_balance must be positive and finite.')
    balance = result.field('wallet_balance').to(torch.float64)
    growth = result.field('log_growth').to(torch.float64)
    volatility = result.field('log_volatility').to(torch.float64)
    volume = result.field('trade_volume').to(torch.float64)
    scaled = growth * config.growth_scale
    growthScore = torch.where(growth < 0, 1 / (1 - scaled), 1 + scaled) ** config.growth_weight
    volatilityScore = torch.exp(-volatility * config.volatility_scale) ** config.volatility_weight
    volumeScore = (-torch.expm1(-volume * config.volume_scale)) ** config.volume_weight
    if config.mode == 'FINALBALANCE':
        scores = -torch.expm1(-balance / initial_balance)
    elif config.mode == 'GROWTHRATE':
        # The reference applies the growth weight only in SHARPERATIO mode.
        scores = torch.where(growth < 0, 1 / (1 - scaled), 1 + scaled)
    elif config.mode == 'VOLATILITY':
        scores = volatilityScore * volumeScore
    else:
        scores = growthScore * volatilityScore * volumeScore
    impliedDrawdown = -torch.expm1(-3 * volatility)
    drawdown = result.field('maximum_drawdown').to(torch.float64)
    accepted = ((impliedDrawdown <= config.max_drawdown) & (drawdown <= config.max_drawdown) &
                (drawdown >= 0) & (balance > 0) & (volatility >= 0) & (volume >= 0) &
                torch.isfinite(balance) & torch.isfinite(growth) & torch.isfinite(volatility) &
                torch.isfinite(volume) & torch.isfinite(drawdown) & torch.isfinite(scores) & (scores > 0))
    # An invalid candidate is distinct from a legitimate zero-valued custom
    # objective. Negative infinity excludes it from best-candidate selection.
    return torch.where(accepted, scores, -math.inf)


@dataclass(frozen = True)
class SimulationPlan:
    candidate_count: int
    analysis_groups: int
    analysis_bar_evaluations: int
    largest_group: int
    analysis_tensor_bytes: int
    estimated_gpu_additional_bytes: int
    builder_workspace_bytes: int = 0
    estimation_note: str = 'Includes declared builder workspace; excludes undeclared builder scratch, kernel-local order scratch, CUDA compilation, and allocator overhead.'
    concurrent_groups: int = 1
    window_count: int = 1
    window_bars: int = 0
    checkpoint_bytes: int = 0


class SimulationObjective:
    """Adapt [candidate, parameter] batches to GPUSimulator.evaluate.

    analysis_builder receives {symbol: {analysis_parameter: value}} and returns
    one shared [symbol, bar, feature] tensor. A builder accepting should_stop as
    a keyword receives the cancellation callback for its own long calculations.
    Pass a fixed analysis tensor when the space has no analysis parameters.
    last_plan reports distinct analyses and an estimated CUDA allocation before
    evaluation. It excludes builder scratch and never claims to eliminate the
    work of evaluating genuinely distinct analysis parameters.
    """
    def __init__(self, space, prices, configs, *, strategy_parameters, analysis = None,
                 analysis_builder = None, strategy = None, scoring = None,
                 initial_balance = 1000.0, simulator = None, memory_limit_bytes = None,
                 plan_callback = None, record_metrics = False, depth = None, consider_slippage = False,
                 timestamps = None, precision = None, partial_limit_fills = False, liquidity = None,
                 execution_scope = None, chunk_bars = 30*1440, market_stream = None,
                 engine_precision = None, analysis_precision = None, inference_precision = None, strategy_parameter_precision = None,
                 buffer_count = None):
        from ..simulation.gpu.engine import GPUSimulator
        self.space = space
        self.precisionGroups=resolve_precision_groups('optimization',precision,engine_precision=engine_precision,
            analysis_precision=analysis_precision,strategy_parameter_precision=strategy_parameter_precision,inference_precision=inference_precision)
        announce_precision_adjustments(self.precisionGroups)
        self.enginePrecision,self.analysisPrecision,self.inferencePrecision=(self.precisionGroups.engine,
            self.precisionGroups.analysis,self.precisionGroups.inference)
        self.strategyParameterPrecision=self.precisionGroups.strategy_parameter
        self.precision=self.analysisPrecision
        self._precisionChecked = False
        self.prices = prices
        if type(chunk_bars) is not int or not 2 <= chunk_bars <= 30*1440:
            raise ValueError('chunk_bars must be an integer from two bars through thirty days.')
        self.chunkBars, self._chunk_cap, self.marketStream = chunk_bars, chunk_bars, market_stream
        if buffer_count is not None and (type(buffer_count) is not int or buffer_count not in (1,2)):
            raise ValueError('buffer_count must be None, one or two.')
        self.bufferCount = buffer_count
        self._selected_buffer_count = 1
        self._family_width = 1
        self.last_stream_diagnostics = None
        if market_stream is not None:
            if prices is not None or any(value is not None for value in (analysis,depth,timestamps,liquidity)):
                raise ValueError('market_stream owns price, analysis, depth, timestamps and liquidity chunks.')
            if (tuple(market_stream.symbols) != space.symbols or
                    len(market_stream.shape) != 3 or market_stream.shape[0] != len(space.symbols) or
                    market_stream.shape[2] != 4 or type(market_stream.shape[1]) is not int or
                    market_stream.shape[1] < 2 or not callable(market_stream.iter_chunks)):
                raise ValueError('market_stream must declare ordered symbols, [symbols,bars,4] and iter_chunks.')
            self._market_shape = tuple(market_stream.shape)
            self._stream_device = torch.device(market_stream.device)
            if self._stream_device.type != 'cuda':
                raise ValueError('market_stream must execute on CUDA; no CPU fallback.')
            if self._stream_device.index is None:
                self._stream_device = torch.device('cuda',torch.cuda.current_device())
        else:
            if not isinstance(prices, torch.Tensor) or prices.device.type != 'cuda':
                raise ValueError('SimulationObjective requires CUDA prices.')
            self._market_shape, self._stream_device = tuple(prices.shape), prices.device
        from ..simulation.gpu.strategies import target_strategy
        self._continuation_safe = getattr(strategy or target_strategy(),'continuation_safe',False) is True
        if market_stream is not None and not self._continuation_safe:
            raise ValueError('Host streaming requires a strategy with developer-declared continuation_safe; '
                             'use the existing full-history path and its memory limit for other callbacks.')
        self._chunked = self._continuation_safe and (market_stream is not None or self._market_shape[1] > chunk_bars)
        from ..simulation.gpu.engine import resolve_symbol_config
        if len(configs)!=len(space.symbols):
            raise ValueError('Symbol order must match prices and configs.')
        self.configs = tuple(resolve_symbol_config(config,symbol) for symbol,config in zip(space.symbols,configs))
        if isinstance(strategy_parameters, Mapping) and set(strategy_parameters) != set(space.symbols):
            raise ValueError('Mixed strategy_parameters must name every configured symbol')
        self.names = ({symbol: tuple(strategy_parameters[symbol]) for symbol in space.symbols}
                      if isinstance(strategy_parameters, Mapping) else tuple(strategy_parameters))
        self.analysis = analysis
        self.analysisBuilder = analysis_builder
        self.strategy = strategy
        components=getattr(strategy,'symbol_strategies',()) or (strategy or target_strategy(),)*len(space.symbols)
        protected=set()
        for symbol,component in zip(space.symbols,components):
            names=self.names[symbol] if isinstance(self.names,Mapping) else self.names
            for index in getattr(component,'protected_parameter_indices',()):
                if type(index) is not int or not 0<=index<len(names):
                    raise ValueError('Protected strategy parameter metadata must match each symbol descriptor')
                protected.update(column for column,spec in enumerate(space.specs) if spec.kind=='strategy' and
                    spec.name==names[index] and spec.scope in ('shared',symbol))
        self._protected_parameter_columns=frozenset(protected)
        # Preserve managed candidates until the engine converts each declared parameter group.
        self._parameter_dtype=torch.float64
        self.scoring = scoring or ScoreConfig()
        self.depth = depth
        self.timestamps = timestamps
        if type(consider_slippage) is not bool:
            raise ValueError('consider_slippage must be boolean.')
        self.considerSlippage = consider_slippage
        if type(partial_limit_fills) is not bool:
            raise ValueError('partial_limit_fills must be boolean.')
        self.partialLimitFills = partial_limit_fills
        self.liquidity = liquidity
        if partial_limit_fills and market_stream is None and (not isinstance(liquidity, torch.Tensor) or
                not isinstance(prices, torch.Tensor) or liquidity.device != prices.device or
                liquidity.shape != (*prices.shape[:2], 3) or liquidity.dtype not in (torch.float32,torch.float64)):
            raise ValueError('Partial LIMIT fills require floating liquidity [symbols,bars,3] on the price device: volume, taker-buy volume, source')
        self.input_precision_notes=[]
        for name,value,used in (('prices',prices,market_stream is None),('depth',depth,consider_slippage),
                                ('liquidity',liquidity,partial_limit_fills)):
            if self.enginePrecision==64 and used and isinstance(value,torch.Tensor) and value.is_floating_point() and value.element_size()<8:
                note=(name+' input was '+str(value.dtype)+'; promoted to FP64, but precision already lost in the input cannot be recovered.')
                self.input_precision_notes.append(note)
                import warnings
                warnings.warn('[Research precision] '+note,UserWarning,stacklevel=2)
        self.initialBalance = initial_balance
        self.simulator = simulator or GPUSimulator()
        self.memoryLimit = memory_limit_bytes
        self.planCallback = plan_callback
        self.last_plan = None
        self.last_memory_budget_bytes = None
        if type(record_metrics) is not bool:
            raise TypeError('record_metrics must be boolean.')
        self.record_metrics = record_metrics
        self.best_metrics = None
        self.best_evaluated_parameters = None
        self._capture_score = -math.inf
        self._capture_epoch = 0
        self._best_epoch = -1
        self._capture_rank = None
        self._best_rank = math.inf
        if memory_limit_bytes is not None and (type(memory_limit_bytes) is not int or memory_limit_bytes < 1):
            raise ValueError('memory_limit_bytes must be a positive integer or None.')
        if plan_callback is not None and not callable(plan_callback):
            raise TypeError('plan_callback must be callable or None.')
        self.cancellableBuilder = False
        if callable(analysis_builder):
            try:
                signature = inspect.signature(analysis_builder)
            except (TypeError, ValueError):
                signature = None
            if signature is not None:
                self.cancellableBuilder = any(parameter.kind == inspect.Parameter.VAR_KEYWORD or
                    (parameter.name == 'should_stop' and parameter.kind != inspect.Parameter.POSITIONAL_ONLY)
                    for parameter in signature.parameters.values())
        self.analysisIndices = [i for i, spec in enumerate(space.specs) if spec.kind == 'analysis']
        if market_stream is None and (analysis is None) == (analysis_builder is None):
            raise ValueError('Provide exactly one fixed analysis tensor or analysis_builder.')
        if self.analysisIndices and analysis_builder is None and market_stream is None:
            raise ValueError('Variable analysis parameters require analysis_builder.')
        self._streams = ()
        from .execution_scope import ExecutionScope
        from types import FunctionType
        # Scope inheritance is explicit metadata. Dynamic __getattr__ (including
        # an unconfigured Mock builder) must not manufacture a scope or run code.
        inherited_scope = inspect.getattr_static(analysis_builder,'execution_scope',None)
        selected_scope = execution_scope if execution_scope is not None else inherited_scope
        self.execution_scope = ExecutionScope() if selected_scope is None else selected_scope
        if not isinstance(self.execution_scope,ExecutionScope):
            raise TypeError('execution_scope must be an optimization ExecutionScope.')
        if isinstance(analysis_builder,FunctionType) and inherited_scope is None:
            analysis_builder.execution_scope = self.execution_scope
        self._evaluation_lock = threading.Lock()
        if self._market_shape[0] != len(space.symbols) or len(self.configs) != len(space.symbols):
            raise ValueError('Symbol order must match prices and configs.')
        expected = {spec.name for spec in space.specs if spec.kind == 'strategy'}
        if isinstance(self.names, Mapping):
            if (set(strategy_parameters) != set(space.symbols) or
                    any(not names or len(set(names)) != len(names) for names in self.names.values()) or
                    {name for names in self.names.values() for name in names} != expected):
                raise ValueError('Mixed strategy_parameters must retain every symbol descriptor in kernel order')
        elif len(set(self.names)) != len(self.names) or set(self.names) != expected:
            raise ValueError('strategy_parameters must list every strategy parameter exactly once, in kernel order.')
        parameter_rows=[]
        for symbol in self.space.symbols:
            names=self.names[symbol] if isinstance(self.names,Mapping) else self.names
            parameter_rows.append(tuple(self.space.indices[('strategy',name,'shared')]
                if ('strategy',name,'shared') in self.space.indices else self.space.indices[('strategy',name,symbol)]
                for name in names))
        self._parameter_symbols=1 if all(row==parameter_rows[0] for row in parameter_rows) else len(self.space.symbols)

    def _plan(self, count, sizes, precision, candidate_item_size, concurrent_groups=1):
        symbols, total_bars = self._market_shape[:2]
        bars = min(total_bars,self.chunkBars+1) if self._chunked else total_bars
        itemSize = self.precisionGroups.engine_carrier//8
        analysisItem = self.precisionGroups.analysis_carrier//8
        parameterItem=8 if self._parameter_dtype==torch.float64 else 4
        features = self.strategy.feature_count if self.strategy is not None else 2
        states = self.strategy.state_size if self.strategy is not None else 1
        if self.strategy is not None and getattr(self.strategy, 'contract', 'target') in ('intent', 'orders'):
            states += 3
        # A legacy builder still materializes its full history. Never advertise
        # bounded preparation until the host-backed streaming provider is used.
        analysis_bars = total_bars if self._chunked and self.analysisBuilder is not None and self.marketStream is None else bars
        analysisBytes = symbols * analysis_bars * features * analysisItem * concurrent_groups * self._family_width
        largest = min(count,max(sizes)*self._family_width)
        # Candidate sort/gather, index map and score buffers scale with C*P;
        # simulation state scales with the largest group, never C*bars.
        groupingBytes = count * (len(self.space.specs) * candidate_item_size + 8 + 2 * 8)
        parameters = self.strategy.parameter_count if self.strategy is not None else (
            max(map(len,self.names.values())) if isinstance(self.names,dict) else len(self.names))
        simulationBytes = largest * (symbols * ((8+states)*itemSize+parameters*parameterItem) + 10 * 8) * concurrent_groups
        tiers = max(len(config.maintenance_tiers) for config in self.configs)
        configurationBytes = symbols * (14 + 4 * tiers) * itemSize * concurrent_groups
        engineDtype=torch.float64 if itemSize==8 else torch.float32
        priceCopy = (symbols*bars*4*itemSize if self.marketStream is not None or self._chunked else
            0 if self.prices.is_contiguous() and self.prices.dtype==engineDtype else self.prices.numel()*itemSize)
        protectedCopies=0
        if not self._chunked:
            for value,used in ((self.depth,self.considerSlippage),(self.liquidity,self.partialLimitFills)):
                if used and isinstance(value,torch.Tensor) and (value.dtype!=engineDtype or not value.is_contiguous()):
                    protectedCopies+=value.numel()*itemSize*concurrent_groups
        owner = self.marketStream if self.marketStream is not None else self.analysisBuilder
        workspace = inspect.getattr_static(owner, 'workspace_bytes', 0)
        if type(workspace) is not int or workspace < 0:
            raise ValueError('Analysis builder workspace_bytes must be a nonnegative integer.')
        checkpoint = 0
        if self._chunked:
            stride = 512 + symbols*((8+states+3)*8+128)
            checkpoint = 2*largest*stride + largest*symbols*parameters*parameterItem
        mixed = getattr(self.strategy,'symbol_strategies',())
        executionCopy = 0
        if mixed and any(component.feature_count != self.strategy.feature_count for component in mixed):
            from ..simulation.gpu.mixed_strategies import analysis_layout
            executionCopy = analysis_layout(mixed)[2]*bars*analysisItem*concurrent_groups
        if itemSize!=analysisItem:
            executionCopy += symbols*bars*4*analysisItem*concurrent_groups
        if parameterItem!=analysisItem:
            executionCopy += largest*self._parameter_symbols*parameters*analysisItem*concurrent_groups
        from ..simulation.gpu.financial_inputs import financial_input_bytes
        from ..simulation.gpu.strategies import target_strategy
        executionCopy += financial_input_bytes(self.strategy or target_strategy(),symbols,bars,largest,
            self._parameter_symbols,continuing=self._chunked,precision=self.enginePrecision)*concurrent_groups
        # A streamed chunk and its one-row-prefixed execution inputs can coexist.
        overlapInputs = (symbols*bars*((4+(13 if self.considerSlippage else 0))*itemSize+features*analysisItem)+
                         (symbols*bars*3*itemSize if self.partialLimitFills else 0)+bars*8) if self.marketStream is not None else 0
        chunkCopies = (symbols*bars*((13*itemSize if self.considerSlippage else 0)+
                       (3*itemSize if self.partialLimitFills else 0))+bars*8) if self._chunked else 0
        additional = groupingBytes + simulationBytes + configurationBytes + analysisBytes + priceCopy * concurrent_groups + protectedCopies + workspace + checkpoint + executionCopy + overlapInputs*self._selected_buffer_count*self._family_width + chunkCopies
        windows = (total_bars+self.chunkBars-1)//self.chunkBars if self._chunked else 1
        return SimulationPlan(count, len(sizes), 0 if self.analysisBuilder is None and self.marketStream is None else len(sizes)*symbols*total_bars,
                              largest, analysisBytes, additional, workspace, concurrent_groups=concurrent_groups,
                              window_count=windows,window_bars=bars,checkpoint_bytes=checkpoint)

    def __call__(self, candidates, *, should_stop = None):
        if not self._evaluation_lock.acquire(blocking=False):
            raise RuntimeError('SimulationObjective cannot evaluate concurrent or recursive calls.')
        try:
            if self.prices is not None and self.prices.device != self._stream_device:
                raise ValueError('SimulationObjective cannot change its CUDA price device.')
            with torch.cuda.device(self._stream_device):
                with self.execution_scope.use('evaluation',self,self._stream_device):
                    return self._evaluate(candidates,should_stop=should_stop)
        finally:
            self._evaluation_lock.release()

    def _parameters(self, key):
        result = {symbol:{} for symbol in self.space.symbols}
        for index,value in zip(self.analysisIndices,key):
            spec = self.space.specs[index]
            symbols = self.space.symbols if spec.scope == 'shared' else (spec.scope,)
            for symbol in symbols:
                result[symbol][spec.name] = round(value,spec.decimals)
        return result

    def _evaluated_parameters(self, values):
        # Store the managed value and its precision settings for identical replay.
        # Parameter rounding belongs to the engine, after analysis grouping.
        return self.space.decode(values)

    def _precision_options(self):
        return dict(engine_precision=self.enginePrecision,analysis_precision=self.analysisPrecision,
            inference_precision=self.inferencePrecision,strategy_parameter_precision=self.strategyParameterPrecision)

    def _advance_chunk(self, prepared, batch, state):
        """Advance one candidate group's ledger, independently of analysis scheduling."""
        continuation,consumed,previous = state['continuation'],state['consumed'],state['previous']
        total = self._market_shape[1]
        prices,features = prepared.prices,prepared.features
        depth=getattr(prepared,'depth',None) if self.considerSlippage else None
        liquidity=getattr(prepared,'liquidity',None) if self.partialLimitFills else None
        times = getattr(prepared,'cuda_timestamps',None)
        engine_dtype=torch.float64 if self.enginePrecision==64 else torch.float32
        if isinstance(prices,torch.Tensor):prices=prices.to(engine_dtype)
        if isinstance(depth,torch.Tensor):depth=depth.to(engine_dtype)
        if isinstance(liquidity,torch.Tensor):liquidity=liquidity.to(engine_dtype)
        if self.marketStream is not None:
            stamps = tuple(prepared.timestamps)
            rows = len(stamps)
            if (tuple(prepared.symbols) != self.space.symbols or not rows or rows>self.chunkBars or
                    (not consumed and rows<2) or consumed+rows>total or
                    any(type(stamp) is not int or stamp%60 or stamp!=stamps[0]+index*60
                        for index,stamp in enumerate(stamps)) or
                    (previous is not None and stamps[0]!=previous+60)):
                raise ValueError('Streamed market chunks must preserve symbol order and consecutive raw minutes.')
            if (prices.shape != (len(self.space.symbols),rows,4) or
                    features.shape[:2] != prices.shape[:2] or prices.device != self._stream_device or
                    features.device != self._stream_device or prices.dtype != (torch.float64 if self.precisionGroups.engine_carrier==64 else torch.float32) or
                    features.dtype != (torch.float64 if self.precisionGroups.analysis_carrier==64 else torch.float32)):
                raise ValueError('Streamed prices and analysis must match their declared precision groups.')
            if self.considerSlippage and (not isinstance(depth,torch.Tensor) or
                    depth.shape != (len(self.space.symbols),rows,13) or depth.device != self._stream_device or
                    depth.dtype != prices.dtype):
                raise ValueError('Streamed slippage requires aligned CUDA engine-precision depth rows.')
            if self.partialLimitFills and (not isinstance(liquidity,torch.Tensor) or
                    liquidity.shape != (len(self.space.symbols),rows,3) or liquidity.device != self._stream_device or
                    liquidity.dtype != prices.dtype):
                raise ValueError('Streamed partial LIMIT fills require aligned CUDA engine-precision liquidity rows.')
            if times is None:
                times = torch.tensor(stamps,device=self._stream_device,dtype=torch.int64)
            elif (times.device != self._stream_device or times.dtype != torch.int64 or
                    times.shape != (rows,) or not torch.equal(times,torch.tensor(stamps,device=times.device))):
                raise ValueError('Streamed device timestamps differ from the canonical minute grid.')
            previous = stamps[-1]
            if continuation is not None:
                prices = torch.cat((continuation.last_prices[:,None],prices),dim=1)
                features = torch.cat((continuation.last_analysis[:,None],features),dim=1)
                times = torch.cat((continuation.last_timestamp,times))
                if self.considerSlippage:
                    depth = torch.cat((continuation.last_depth[:,None],depth),dim=1)
                if self.partialLimitFills:
                    liquidity = torch.cat((continuation.last_liquidity[:,None],liquidity),dim=1)
        else:
            rows = prepared.new_rows
        consumed += rows
        options = dict(continuation=continuation,return_continuation=consumed<total,
            _allow_pipeline=False)
        if times is not None: options['timestamps'] = times
        if self.considerSlippage: options.update(consider_slippage=True,depth=depth)
        if self.partialLimitFills: options.update(partial_limit_fills=True,liquidity=liquidity.to(prices.dtype).contiguous())
        state['result'] = None
        result = self.simulator.evaluate(prices,features,batch,self.configs,
            initial_balance=self.initialBalance,strategy=self.strategy,precision=self.enginePrecision,
            operation='optimization',**self._precision_options(),**options)
        continuation = result.continuation
        state.update(continuation=continuation,consumed=consumed,previous=previous,result=result)
        return result

    def _evaluate_chunks(self, parameters, batch, should_stop):
        """Advance shared analysis once per group and every candidate's own ledger.

        A host-backed provider returns only newly analysed rows. Its analysis
        recurrence never sees the trading overlap; only the saved last input is
        prefixed to the next execution. Legacy builders retain their declared
        full-history allocation until callers adopt the provider API.
        """
        from types import SimpleNamespace
        def check():
            if should_stop is not None and should_stop():
                raise OptimizationCancelled('Parameter search was cancelled during a market chunk.')
        total = self._market_shape[1]
        if self.marketStream is not None:
            factory = lambda: self.marketStream.iter_chunks(parameters,chunk_bars=self.chunkBars,should_stop=should_stop)
            if self._selected_buffer_count==2:
                from .streaming_market_analysis import _AheadMarketChunks
                iterator = _AheadMarketChunks(factory,self._stream_device,self.last_stream_diagnostics)
            else:
                iterator = iter(factory())
        else:
            analysis = self.analysis
            if self.analysisBuilder is not None:
                analysis = (self.analysisBuilder(parameters,should_stop=should_stop) if self.cancellableBuilder else
                            self.analysisBuilder(parameters))
            def resident():
                for start in range(0,total,self.chunkBars):
                    check()
                    end,begin = min(total,start+self.chunkBars),max(0,start-1)
                    yield SimpleNamespace(prices=self.prices[:,begin:end],features=analysis[:,begin:end],
                        depth=None if self.depth is None else self.depth[:,begin:end],
                        liquidity=None if self.liquidity is None else self.liquidity[:,begin:end],
                        cuda_timestamps=None if self.timestamps is None else self.timestamps[begin:end],
                        new_rows=end-start)
            iterator = resident()
        continuation = None
        consumed,previous = 0,None
        result = None
        state = dict(continuation=None,consumed=0,previous=None,result=None)
        try:
            for prepared in iterator:
                check()
                if self.marketStream is not None and self._selected_buffer_count==1:
                    self.last_stream_diagnostics['prepared_chunks'] += 1
                    self.last_stream_diagnostics['consumed_chunks'] += 1
                result = None
                result = self._advance_chunk(prepared,batch,state)
                continuation,consumed = state['continuation'],state['consumed']
                del prepared
                check()
            if consumed != total or result is None or continuation is not None:
                raise ValueError('Streamed optimization did not cover every declared market bar.')
            return result
        finally:
            close = getattr(iterator,'close',None)
            if callable(close): close()

    def _evaluate_family(self, parameters, batches, should_stop):
        """Consume one bounded analysis family with separate candidate ledgers."""
        factory = lambda: self.marketStream.iter_group_chunks(parameters,chunk_bars=self.chunkBars,
                                                               should_stop=should_stop)
        if self._selected_buffer_count==2:
            from .streaming_market_analysis import _AheadMarketChunks
            iterator = _AheadMarketChunks(factory,self._stream_device,self.last_stream_diagnostics)
        else:
            iterator = iter(factory())
        states = [dict(continuation=None,consumed=0,previous=None,result=None) for _ in batches]
        try:
            for prepared in iterator:
                if should_stop is not None and should_stop(): raise OptimizationCancelled()
                if not isinstance(prepared,(tuple,list)) or len(prepared)!=len(batches):
                    raise ValueError('Grouped market chunks must retain every ordered analysis group.')
                if self._selected_buffer_count==1:
                    self.last_stream_diagnostics['prepared_chunks'] += 1
                    self.last_stream_diagnostics['consumed_chunks'] += 1
                if any(tuple(item.timestamps)!=tuple(prepared[0].timestamps) for item in prepared):
                    raise ValueError('Grouped market chunks must share the exact timestamp boundary.')
                for item,batch,state in zip(prepared,batches,states):
                    if should_stop is not None and should_stop(): raise OptimizationCancelled()
                    self._advance_chunk(item,batch,state)
                del prepared,item
            if any(state['consumed']!=self._market_shape[1] or state['result'] is None or
                   state['continuation'] is not None for state in states):
                raise ValueError('Grouped optimization did not cover every declared market bar.')
            return tuple(state['result'] for state in states)
        finally:
            close = getattr(iterator,'close',None)
            if callable(close): close()

    def _evaluate(self, candidates, *, should_stop = None):
        def checkStop():
            if should_stop is not None and should_stop():
                raise OptimizationCancelled('Parameter search was cancelled during an analysis group.')

        checkStop()
        if candidates.device != self._stream_device or candidates.ndim != 2 or candidates.shape[1] != len(self.space.specs):
            raise ValueError('Candidate batch must match the CUDA price device and parameter space.')
        if not len(candidates):
            raise ValueError('Candidate batch must not be empty.')
        if not self._precisionChecked:
            require_precision('optimization',self.enginePrecision,device=candidates.device)
            require_precision('simulation',self.precisionGroups.engine_carrier,device=candidates.device)
            require_precision('optimization', self.analysisPrecision, device = candidates.device)
            from ..simulation.gpu.strategy_precision import require_strategy_precision
            from ..simulation.gpu.strategies import target_strategy
            require_strategy_precision(self.strategy or target_strategy(), self.enginePrecision)
            self._precisionChecked = True
        precision = self.precision
        calculationDtype = self._parameter_dtype
        # One CPU transfer and one hash pass replace per-group CUDA mask scans
        # and per-group scalar transfers. Group construction is O(C*A), where A
        # is the number of analysis parameters, even when all rows are unique.
        if self.analysisIndices:
            rows = candidates[:, self.analysisIndices].detach().cpu().tolist()
            groups = {}
            for index, row in enumerate(rows):
                groups.setdefault(tuple(row), []).append(index)
        else:
            groups = {(): list(range(len(candidates)))}
        sizes = [len(indices) for indices in groups.values()]
        family_key = inspect.getattr_static(self.marketStream,'group_key',None)
        grouped_chunks = inspect.getattr_static(self.marketStream,'iter_group_chunks',None)
        if callable(family_key):
            family_key = self.marketStream.group_key
        families = {}
        offset = 0
        for key,indices in groups.items():
            parameters = self._parameters(key)
            family = family_key(parameters) if callable(family_key) and callable(grouped_chunks) else None
            family = ('private',offset) if family is None else ('shared',family)
            families.setdefault(family,[]).append((key,indices,offset,offset+len(indices),parameters))
            offset += len(indices)
        self._family_width = max(map(len,families.values()))
        self._selected_buffer_count = (2 if self.marketStream is not None and self.bufferCount!=1 else 1)
        self.last_stream_diagnostics = dict(selected_buffer_count=self._selected_buffer_count,
            prepared_chunks=0,consumed_chunks=0,prefetched_chunks=0,max_pending_chunks=0,fallback_reason=None,
            analysis_group_width=self._family_width)
        from ..simulation.gpu.engine import GPUSimulator
        concurrency = 2 if (not self._chunked and len(groups)>1 and type(self.simulator) is GPUSimulator and
            inspect.getattr_static(self.analysisBuilder,'overlap_safe',False) is True) else 1
        configure = inspect.getattr_static(self.analysisBuilder,'configure_parallelism',None)
        def plan():
            self.last_plan = self._plan(len(candidates), sizes, 32, candidates.element_size(), concurrency)
            free,_=torch.cuda.mem_get_info(candidates.device)
            self.last_memory_budget_bytes=(int(free) if self.memoryLimit is None else min(int(free),self.memoryLimit))
            if self.planCallback is not None:
                self.planCallback(self.last_plan)
            if self.last_plan.estimated_gpu_additional_bytes > self.last_memory_budget_bytes:
                reason = (' Full history is retained because this callback does not declare continuation_safe.'
                          if not self._continuation_safe and self._market_shape[1]>self._chunk_cap else '')
                raise MemoryError(f'Estimated additional CUDA allocation {self.last_plan.estimated_gpu_additional_bytes} '
                                  f'bytes exceeds available evaluation budget={self.last_memory_budget_bytes}; '
                                  + self.last_plan.estimation_note + reason)
        if self._chunked:
            self.chunkBars = self._chunk_cap
        try:
            plan()
        except MemoryError:
            # Negotiate a smaller schedule before allocating or submitting work.
            if concurrency == 1 and not callable(configure) and not self._chunked:
                raise
            concurrency = 1
            if callable(configure):
                configure(1)
            if self._chunked and self.last_memory_budget_bytes is not None:
                maximum_width = self._family_width
                def fit_family():
                    lower,upper,best = 1,maximum_width,None
                    while lower<=upper:
                        self._family_width = (lower+upper)//2
                        proposed = self._plan(len(candidates),sizes,32,candidates.element_size(),1)
                        if proposed.estimated_gpu_additional_bytes<=self.last_memory_budget_bytes:
                            best,lower = self._family_width,self._family_width+1
                        else:
                            upper = self._family_width-1
                    self._family_width = 1 if best is None else best
                    return best
                fitting = fit_family()
                if fitting is None and self._selected_buffer_count==2:
                    self._selected_buffer_count = 1
                    fitting = fit_family()
                self.last_stream_diagnostics.update(selected_buffer_count=self._selected_buffer_count,
                    analysis_group_width=self._family_width,fallback_reason='available CUDA memory budget')
                if fitting is None:
                    lower,upper = 2,self.chunkBars
                    best = None
                    while lower<=upper:
                        middle = (lower+upper)//2
                        self.chunkBars = middle
                        proposed = self._plan(len(candidates),sizes,32,candidates.element_size(),1)
                        if proposed.estimated_gpu_additional_bytes<=self.last_memory_budget_bytes:
                            best,lower = middle,middle+1
                        else:
                            upper = middle-1
                    self.chunkBars = 2 if best is None else best
            plan()
        checkStop()
        order = None
        if len(groups) > 1:
            order = torch.tensor([index for indices in groups.values() for index in indices],
                                  device = candidates.device, dtype = torch.int64)
            orderedCandidates = candidates.index_select(0, order)
        else:
            orderedCandidates = candidates
        scores = torch.empty(len(candidates), device = candidates.device, dtype = torch.float64)
        caller = torch.cuda.current_stream(candidates.device)
        if concurrency>1 and not self._streams:
            self._streams = self.execution_scope.streams('evaluation',self,self._stream_device)
        streams = self._streams[:concurrency] if concurrency>1 else ()
        pending = deque()
        def capture(item):
            result, groupScores, indices, ready, analysis, batch = item
            if ready is not None:
                caller.wait_event(ready)
                from ..simulation.gpu.streaming_work import record_tensors
                record_tensors((result.stats,groupScores),caller)
            # Retain only the winning statistics while they are already available.
            # Canonical ranks preserve family/seeker tie order after GPU regrouping.
            capture_parameters=self.record_metrics
            value = float(groupScores.max()) if capture_parameters else -math.inf
            if capture_parameters and math.isfinite(value) and value >= self._capture_score:
                sourceIndices = torch.tensor(indices, device = candidates.device)
                ranks = sourceIndices if self._capture_rank is None else self._capture_rank[sourceIndices]
                eligible = torch.where(groupScores == value, ranks, torch.iinfo(torch.int64).max)
                local = int(eligible.argmin())
                rank = int(ranks[local])
                if value > self._capture_score or (self._best_epoch == self._capture_epoch and rank < self._best_rank):
                    self._capture_score, self._best_epoch, self._best_rank = value, self._capture_epoch, rank
                    self.best_evaluated_parameters=self._evaluated_parameters(candidates[indices[local]])
                    self.best_metrics = {name: float(result.field(field)[local]) for name, field in
                        (('finalBalance', 'wallet_balance'), ('growthRate', 'log_growth'),
                         ('volatility', 'log_volatility'), ('tradeVolume', 'trade_volume'),
                         ('nTrades', 'trade_count'))}
                    self.best_metrics['nTrades'] = int(self.best_metrics['nTrades'])
        if self.marketStream is not None and self._family_width>1:
            for family in families.values():
                for begin in range(0,len(family),self._family_width):
                    checkStop()
                    unit = family[begin:begin+self._family_width]
                    batches = tuple(self.space.strategy_tensor(orderedCandidates[start:stop],self.names).to(calculationDtype)
                                    for _,_,start,stop,_ in unit)
                    results = (self._evaluate_family(tuple(item[4] for item in unit),batches,should_stop)
                               if len(unit)>1 else (self._evaluate_chunks(unit[0][4],batches[0],should_stop),))
                    for (_,indices,start,stop,_),batch,result in zip(unit,batches,results):
                        groupScores = score_results(result,self.initialBalance,self.scoring)
                        scores[start:stop] = groupScores
                        capture((result,groupScores,indices,None,None,batch))
                    del results,batches,result,batch,groupScores
            checkStop()
            if order is not None:
                restored = torch.empty_like(scores)
                restored[order] = scores
                scores = restored
            return scores
        start = 0
        prefetch = inspect.getattr_static(self.analysisBuilder,'prefetch_many',None)
        prefetch_keys = iter(groups) if callable(prefetch) and not self._chunked else None
        try:
            for group, (key, indices) in enumerate(groups.items()):
                checkStop()
                if prefetch_keys is not None and group % concurrency == 0:
                    from itertools import islice
                    prefetch(tuple(self._parameters(item) for item in islice(prefetch_keys,concurrency)),
                             should_stop=should_stop)
                stop = start + len(indices)
                parameters = self._parameters(key) if self._chunked or self.analysisBuilder is not None else None
                if self._chunked:
                    analysis = None
                elif self.analysisBuilder is None:
                    analysis = self.analysis
                else:
                    if self.cancellableBuilder:
                        analysis = self.analysisBuilder(parameters, should_stop=should_stop)
                    else:
                        analysis = self.analysisBuilder(parameters)
                checkStop()
                batch = self.space.strategy_tensor(orderedCandidates[start:stop], self.names).to(calculationDtype)
                checkStop()
                options = {}
                if not self._chunked:
                    if self.depth is not None or self.considerSlippage:
                        options.update(depth=self.depth,consider_slippage=self.considerSlippage)
                    if self.timestamps is not None:
                        options['timestamps'] = self.timestamps
                    if self.partialLimitFills:
                        options.update(partial_limit_fills=True,liquidity=self.liquidity.to(
                            torch.float64 if self.enginePrecision==64 else torch.float32).contiguous())
                stream = streams[group % len(streams)] if streams else None
                if stream is not None:
                    stream.wait_stream(caller)
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    if self._chunked:
                        result = self._evaluate_chunks(parameters,batch,should_stop)
                    else:
                        result = self.simulator.evaluate(self.prices,analysis,batch,self.configs,
                            initial_balance=self.initialBalance,strategy=self.strategy,precision=self.enginePrecision,
                            operation='optimization',**self._precision_options(),**options)
                    groupScores = score_results(result,self.initialBalance,self.scoring)
                    if stream is not None:
                        scores.record_stream(stream)
                    scores[start:stop] = groupScores
                    ready = torch.cuda.Event() if stream is not None else None
                    if ready is not None:
                        ready.record(stream)
                pending.append((result,groupScores,indices,ready,analysis,batch))
                del result,groupScores,analysis,batch
                if len(pending) >= concurrency:
                    capture(pending.popleft())
                start = stop
            while pending:
                checkStop()
                capture(pending.popleft())
            checkStop()
        except BaseException as error:
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error,'add_note'):
                        error.add_note('Optimization stream cleanup failed: '+str(cleanup_error))
            raise
        if order is not None:
            restored = torch.empty_like(scores)
            restored[order] = scores
            scores = restored
        return scores


@dataclass(frozen = True)
class OptimizerConfig:
    seeker_points: int = 8
    batch_size: int = 128
    max_steps: int = 100
    repetitions: int = 1
    learning_rate: float = 0.01
    delta_ratio: float = 0.1
    beta_velocity: float = 0.9
    beta_momentum: float = 0.99
    repopulation_ratio: float = 0.1
    repopulation_interval: int = 10
    repopulation_guide_ratio: float = 0.5
    repopulation_decay_rate: float = 0.1
    scoring_samples: int = 20
    termination_threshold: float = 0.0001
    seed: int = 1729

    def __post_init__(self):
        for name in ('seeker_points', 'batch_size', 'max_steps', 'repetitions',
                      'repopulation_interval', 'scoring_samples'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer.')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('seed must be a nonnegative integer below 2**63.')
        for name in ('learning_rate', 'delta_ratio', 'repopulation_decay_rate'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} must be in (0, 1].')
        for name in ('beta_velocity', 'beta_momentum'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f'{name} must be in [0, 1).')
        for name in ('repopulation_ratio', 'repopulation_guide_ratio', 'termination_threshold'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0, 1].')


@dataclass(frozen = True)
class StepSummary:
    repetition: int
    step: int
    best_score: float | None
    evaluations: int
    repopulated: int
    improvement_ema: float | None
    stopped: bool


@dataclass(frozen = True)
class OptimizationResult:
    best_parameters: dict
    best_score: float
    steps: tuple
    evaluations: int
    best_metrics: dict | None = None
    records: tuple = ()
    best_evaluated_parameters: dict | None = None


class OptimizationCancelled(RuntimeError):
    """The caller stopped a search before its next simulation batch."""


class NoValidCandidates(RuntimeError):
    """Every evaluated simulation candidate failed its scoring constraints."""


class ParameterOptimizer:
    """Seeded finite-difference ascent; objective(batch[C,D]) returns scores[C].

    Finite custom scores, including zero and negative values, are valid.
    Negative infinity excludes a candidate; NaN and positive infinity are errors.
    A search with no valid candidate raises NoValidCandidates.
    """
    def __init__(self, space, objective, config = None, *, device = 'cuda', precision = None):
        self.space = space
        self.objective = objective
        self.config = config or OptimizerConfig()
        self.device = torch.device(device)
        selected = objective.precision if precision is None and isinstance(objective, SimulationObjective) else precision
        if isinstance(objective, SimulationObjective) and selected is not None:
            from ..simulation.gpu.precision import effective_analysis_precision
            selected = effective_analysis_precision(resolve_precision('optimization', selected))
        self.precision = resolve_precision('optimization', selected)
        if isinstance(objective, SimulationObjective) and self.precision != objective.precision:
            raise ValueError('Optimizer and simulation objective precision must match.')
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('Parameter search supports CPU objectives or CUDA simulation only.')
        if self.device.type == 'cpu' and self.precision != 32:
            raise ValueError('FP16 parameter search requires a CUDA objective with native precision support.')

    def run(self, *, should_stop = None, progress = None):
        """Run until complete, reporting each StepSummary through progress.

        should_stop is checked before every objective batch and search step.
        An in-flight CUDA launch completes normally; cancellation prevents new
        batches and raises OptimizationCancelled without changing live services.
        """
        if self.device.type == 'cuda':
            required = self.objective.enginePrecision if isinstance(self.objective, SimulationObjective) else self.precision
            require_precision('optimization', required, device = self.device)
            if isinstance(self.objective, SimulationObjective):
                from ..simulation.gpu.strategy_precision import require_strategy_precision
                from ..simulation.gpu.strategies import target_strategy
                require_strategy_precision(self.objective.strategy or target_strategy(), self.objective.enginePrecision)
        if any(callback is not None and not callable(callback) for callback in (should_stop, progress)):
            raise TypeError('should_stop and progress must be callable or None.')
        with torch.no_grad():
            if isinstance(self.objective, SimulationObjective):
                self.objective._capture_score = -math.inf
                self.objective._best_epoch = -1
                self.objective._capture_rank = None
                self.objective.best_metrics = None
                self.objective.best_evaluated_parameters = None
            return self._run(should_stop, progress)

    def _run(self, should_stop, progress):
        def checkStop():
            if should_stop is not None and should_stop():
                raise OptimizationCancelled('Parameter search was cancelled before the next batch.')

        checkStop()
        config, space = self.config, self.space
        # Search administration remains FP64 regardless of the FP32 simulation
        # arithmetic. Only SimulationObjective casts the actual kernel parameters.
        dtype = torch.float64
        def tensor(value):
            return torch.tensor(value, device = self.device, dtype = dtype)
        lower, upper, factors = tensor(space.minimum), tensor(space.maximum), tensor(space.factors)
        fixedMask = torch.tensor([value is not None for value in space.fixed], device = self.device)
        fixed = tensor([value or 0 for value in space.fixed])
        active = [index for index, value in enumerate(space.fixed) if value is None]
        if not bool(torch.isfinite(lower).all() & torch.isfinite(upper).all() & torch.isfinite(factors).all()):
            raise ValueError('Parameter bounds exceed the configured floating-point precision.')
        generator = torch.Generator(device = self.device).manual_seed(config.seed)
        bestScore, bestParameters, evaluations, summaries = -math.inf, None, 0, []
        records = []

        def project(values):
            values = (torch.round(values * factors) / factors).clamp(lower, upper)
            return torch.where(fixedMask, fixed, values)

        def randomValues(count):
            return project(torch.rand((count, len(space.specs)), device = self.device,
                                      dtype = dtype, generator = generator) * (upper - lower) + lower)

        def evaluateBatch(batch, *, track_best = True):
            nonlocal bestScore, bestParameters, evaluations
            checkStop()
            if isinstance(self.objective, SimulationObjective):
                if self.objective._capture_rank is None:
                    self.objective._capture_epoch += 1
                scores = self.objective(batch, should_stop = should_stop)
            else:
                scores = self.objective(batch)
            if not isinstance(scores, torch.Tensor) or scores.shape != (len(batch),):
                raise ValueError('Objective must return one torch scalar score per candidate.')
            if scores.device != batch.device or not scores.is_floating_point():
                raise ValueError('Objective scores must be floating-point tensors on the candidate device.')
            scores = scores.detach().to(dtype)
            if bool((torch.isnan(scores) | torch.isposinf(scores)).any()):
                raise ValueError('Objective scores must be finite or negative infinity for invalid candidates.')
            if track_best:
                value, index = scores.max(dim = 0)
                value = float(value)
                if value > bestScore:
                    bestScore = value
                    bestParameters = batch[int(index)].clone()
            evaluations += len(batch)
            return scores

        def evaluate(values):
            parts = []
            for start in range(0, len(values), config.batch_size):
                batch = values[start:start + config.batch_size].contiguous()
                parts.append(evaluateBatch(batch))
            return torch.cat(parts)

        activeIndices = torch.tensor(active, device = self.device, dtype = torch.int64)

        def evaluateSearch(base):
            """Combine base and all active +/- coordinates into bounded batches.

            Scores retain the original family-first ordering: zero is the base
            population; families 1/2, 3/4, ... are coordinate plus/minus probes.
            Fixed-analysis CUDA simulations execute each seeker's neighbors
            together to reduce divergence. Custom objectives and variable
            analyses retain their original order. Only the current
            [batch_size, P] candidates are materialized in either case.
            """
            nonlocal bestScore, bestParameters
            count = len(base)
            families = 1 + 2 * len(active)
            total = count * families
            neighbors = (self.device.type == 'cuda' and isinstance(self.objective, SimulationObjective)
                         and not self.objective.analysisIndices and bool(active))
            if neighbors:
                self.objective._capture_epoch += 1
            scores = torch.empty(total, device = self.device, dtype = dtype)
            delta = torch.maximum((base.abs() * config.delta_ratio * factors).round() / factors, 1 / factors)

            def makeBatch(family, seeker):
                batch = base[seeker].clone()
                if active:
                    dimension = activeIndices[(family - 1).clamp(min = 0) // 2]
                    direction = torch.where(family == 0, 0, 1 - 2 * ((family - 1) % 2))
                    rows = torch.arange(len(seeker), device = self.device)
                    batch[rows, dimension] += delta[seeker, dimension] * direction
                    batch = project(batch)
                return batch.contiguous()

            for start in range(0, total, config.batch_size):
                checkStop()
                stop = min(total, start + config.batch_size)
                indices = torch.arange(start, stop, device = self.device)
                if neighbors:
                    seeker, family = indices // families, indices % families
                    self.objective._capture_rank = family * count + seeker
                    scores[family * count + seeker] = evaluateBatch(makeBatch(family, seeker), track_best = False)
                else:
                    family, seeker = indices // count, indices % count
                    scores[start:stop] = evaluateBatch(makeBatch(family, seeker))
            if neighbors:
                self.objective._capture_rank = None
                # Delaying selection until canonical score order is restored
                # preserves the original earliest-family/earliest-seeker tie.
                # Rebuild only the winning row, never a full candidate tensor.
                value, index = scores.max(dim = 0)
                value = float(value)
                if value > bestScore:
                    bestScore = value
                    bestParameters = makeBatch((index // count).reshape(1), (index % count).reshape(1))[0].clone()
            scoreGrid = scores.reshape(families, count)
            gradient = torch.zeros_like(base)
            if active:
                plus, minus = scoreGrid[1::2].T, scoreGrid[2::2].T
                # Neither invalid endpoints nor clamped zero-distance pairs
                # can produce an infinite/NaN numerical gradient.
                valid = torch.isfinite(plus) & torch.isfinite(minus)
                plus = torch.where(valid, plus, 0)
                minus = torch.where(valid, minus, 0)
                distance = (project(base + delta) - project(base - delta))[:, activeIndices]
                gradient[:, activeIndices] = torch.where(valid & (distance != 0), (plus - minus) /
                    torch.where(distance != 0, distance, 1), 0)
            return scoreGrid.max(dim = 0).values, gradient

        for repetition in range(1, config.repetitions + 1):
            base = randomValues(config.seeker_points if active else 1)
            velocity, momentum = torch.zeros_like(base), torch.zeros_like(base)
            previous, improvements, ema = None, deque(maxlen = config.scoring_samples), None
            repetitionBest = -math.inf
            for step in range(1, config.max_steps + 1):
                checkStop()
                before = evaluations
                seekerScores, gradient = evaluateSearch(base)
                repetitionBest = max(repetitionBest, float(seekerScores.max()))
                velocity = config.beta_velocity * velocity + (1 - config.beta_velocity) * gradient.square()
                momentum = config.beta_momentum * momentum + (1 - config.beta_momentum) * gradient
                update = config.learning_rate * (momentum / (1 - config.beta_momentum**step)) / (
                    (velocity / (1 - config.beta_velocity**step)).sqrt() + 1e-8)
                rounded = project(base + update)
                stalled = (update.abs() > 1e-8) & (rounded == base)
                base = project(torch.where(stalled, base + update.sign() / factors, rounded))
                if previous is not None and math.isfinite(previous) and math.isfinite(repetitionBest):
                    improvement = (repetitionBest - previous) / max(abs(previous), 1e-12)
                    improvements.append(improvement)
                    if len(improvements) == config.scoring_samples:
                        weight = 2 / (config.scoring_samples + 1)
                        ema = sum(improvements) / len(improvements) if ema is None else (
                            improvement * weight + ema * (1 - weight))
                previous = repetitionBest
                stopped = not active or (ema is not None and ema <= config.termination_threshold)
                repopulated = 0
                if not stopped and step < config.max_steps and step % config.repopulation_interval == 0:
                    repopulated = min(len(base) - 1, int(len(base) * config.repopulation_ratio))
                    if repopulated:
                        order = seekerScores.argsort(descending = True)
                        survivors, replaced = order[:-repopulated], order[-repopulated:]
                        guided = int(repopulated * config.repopulation_guide_ratio)
                        replacements = randomValues(repopulated)
                        if guided:
                            survived = base[survivors]
                            std = survived.std(dim = 0, correction = 0) * math.exp(
                                -(step // config.repopulation_interval - 1) * config.repopulation_decay_rate)
                            std = torch.maximum(std, 2 / factors)
                            noise = torch.randn((guided, len(space.specs)), device = self.device,
                                                dtype = dtype, generator = generator)
                            replacements[-guided:] = project(survived.mean(dim = 0) + noise * std)
                        base[replaced] = replacements
                        velocity[replaced], momentum[replaced] = 0, 0
                # Include the final updated population; no unmeasured parameters are reported.
                if not stopped and step == config.max_steps:
                    evaluate(base)
                if bestParameters is not None and (not records or bestScore > records[-1]['score']):
                    metrics = getattr(self.objective, 'best_metrics', None)
                    if metrics is not None:
                        decoded = (self.objective.best_evaluated_parameters if
                            isinstance(self.objective,SimulationObjective) and self.objective.best_evaluated_parameters is not None else space.decode(bestParameters))
                        records.append({'repetitionIndex': repetition - 1,
                            'tradeParams': decoded['strategy'], 'modelParams': decoded['analysis'],
                            **metrics, 'score': bestScore})
                summaries.append(StepSummary(repetition, step, bestScore if bestParameters is not None else None, evaluations - before,
                                             repopulated, ema, stopped))
                if progress is not None:
                    progress(summaries[-1])
                if stopped:
                    break
            if not active:
                break
        if bestParameters is None:
            raise NoValidCandidates(f'No valid candidate among {evaluations} evaluations; '
                                    'review drawdown constraints, score weights, and input data.')
        return OptimizationResult(space.decode(bestParameters), bestScore, tuple(summaries), evaluations,
                                  getattr(self.objective, 'best_metrics', None), tuple(records),
                                  getattr(self.objective,'best_evaluated_parameters',None))
