"""Host-owned market histories, replayed through bounded analysis sessions."""
from copy import deepcopy
import threading
import queue

import numpy
import torch

from ..simulation.gpu.market_input import DenseMarketTable, FORMAT, WIDTHS, _validate_payload, array_payload


class _AheadMarketChunks:
    """One analysis producer, one pending chunk, and explicit CUDA ownership.

    The consumer grants exactly one new preparation when it takes a chunk.
    Thus a trading chunk and its successor are the only live output buffers.
    The source iterator is created, advanced and closed on its owning thread.
    """
    def __init__(self, factory, device, diagnostics):
        self.factory, self.device, self.diagnostics = factory, device, diagnostics
        self.pending = queue.Queue(maxsize=1)
        self.consumed = 0
        self.request = threading.Semaphore(1)
        self.stopped = threading.Event()
        self.stream = torch.cuda.Stream(device=device)
        self.initial = torch.cuda.Event()
        self.initial.record(torch.cuda.current_stream(device))
        self.worker = threading.Thread(target=self._produce, name='Research market analysis', daemon=True)
        self.worker.start()

    def _produce(self):
        iterator = None
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.no_grad():
                self.stream.wait_event(self.initial)
                iterator = iter(self.factory())
                while True:
                    self.request.acquire()
                    if self.stopped.is_set():
                        break
                    try:
                        prepared = next(iterator)
                    except StopIteration:
                        self.pending.put((None,None,None))
                        break
                    ready = torch.cuda.Event()
                    ready.record(self.stream)
                    self.diagnostics['prepared_chunks'] += 1
                    self.diagnostics['max_pending_chunks'] = 1
                    self.pending.put((prepared,ready,None))
                    del prepared,ready
        except BaseException as error:
            self.pending.put((None,None,error))
        finally:
            try:
                # Draining only this producer also makes exceptional cleanup
                # safe for pinned input and recurrence state lifetimes.
                self.stream.synchronize()
                if iterator is not None:
                    close = getattr(iterator,'close',None)
                    if callable(close): close()
            except BaseException as error:
                self.cleanup_error = error

    def __iter__(self): return self

    def __next__(self):
        prepared,ready,error = self.pending.get()
        if error is not None: raise error
        if prepared is None: raise StopIteration
        caller = torch.cuda.current_stream(self.device)
        caller.wait_event(ready)
        from ..simulation.gpu.streaming_work import record_tensors
        for item in prepared if isinstance(prepared,(tuple,list)) else (prepared,):
            record_tensors(vars(item),caller)
        self.diagnostics['consumed_chunks'] += 1
        self.consumed += 1
        if self.consumed>1:
            self.diagnostics['prefetched_chunks'] += 1
        self.request.release()
        return prepared

    def close(self):
        self.stopped.set()
        self.request.release()
        # A failure/cancellation can leave an unconsumed successor in the queue.
        # Release it before joining so the producer cannot block on publication.
        while self.worker.is_alive():
            try: self.pending.get(timeout=.05)
            except queue.Empty: pass
            self.worker.join(timeout=.05)
        if hasattr(self,'cleanup_error'):
            raise self.cleanup_error


class StreamingMarketAnalysis:
    """Replay already bound features without a full-market CUDA context.

    The caller owns immutable host rows and candidate/model configuration. Each
    iteration creates a fresh chronological simulator analysis session. Neither
    completed histories nor continuation state are shared between candidates.
    Chunks contain no trading overlap; the evaluator owns its final-row bridge.
    Consumers must close an unfinished iterator, and release each returned
    history before requesting another chunk.
    """
    def __init__(self, raw_by_symbol, precisions, *, features_by_symbol,
                 analysis_parameters=None, models=None, registry=None, combined=None,
                 precision=32, device='cuda', max_bytes=None,
                 include_depth=False, partial_limit_fills=False, engine_precision=None, workload=None):
        self.workload = dict(workload or {})
        from common import constants
        if type(precision) is not int or precision not in (16,32,64):
            raise ValueError('Streaming market precision must be 16, 32 or 64')
        if type(include_depth) is not bool or type(partial_limit_fills) is not bool:
            raise ValueError('Streaming depth and partial LIMIT options must be booleans')
        self.device = torch.device(device)
        if self.device.type!='cuda':
            raise ValueError('Streaming optimization requires CUDA; CPU fallback is disabled')
        if max_bytes is None:
            max_bytes=int(torch.cuda.mem_get_info(self.device)[0])
            if max_bytes<=0:
                raise MemoryError('No free CUDA memory is available for streaming market preparation')
        if type(max_bytes) is not int or max_bytes<=0:
            raise ValueError('Streaming market memory budget must be a positive integer or available CUDA memory')
        self.symbols = tuple(raw_by_symbol)
        if not self.symbols or tuple(features_by_symbol)!=self.symbols:
            raise ValueError('Streaming features must preserve the exact market symbol order')
        self.features = deepcopy({symbol:tuple(features_by_symbol[symbol]) for symbol in self.symbols})
        widths = {len(features) for features in self.features.values()}
        if len(widths)!=1:
            raise ValueError('Streaming symbols require identical padded feature widths')
        self.precisions = deepcopy(precisions)
        self.analysis_parameters = deepcopy(analysis_parameters or {})
        self.models, self.registry = dict(models or {}), registry
        self.combined = deepcopy(combined or {})
        self.has_combined = any(feature.source=='combined' for features in self.features.values() for feature in features)
        if self.has_combined and registry is None:
            raise ValueError('Combined streaming requires its registered callbacks')
        self.precision, self.max_bytes = precision, max_bytes
        from ..simulation.gpu.pipeline import _price_dtype
        self.engine_precision = engine_precision
        self.price_dtype = _price_dtype(precision,engine_precision)
        self.include_depth, self.partial_limit_fills = include_depth, partial_limit_fills
        self.raw, self.timestamps = {}, None
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        for symbol in self.symbols:
            self.raw[symbol] = {}
            for target, table in raw_by_symbol[symbol].items():
                if target not in WIDTHS:
                    raise ValueError('Unsupported streaming market table: '+str(target))
                if not isinstance(table,DenseMarketTable) and any(stamp!=row[0] for stamp,row in table.items()):
                    raise ValueError('Streaming row openings must match their timestamp keys')
                payload = dict(format=FORMAT,timestamps=table.timestamp_array,values=table.rows) if isinstance(
                    table,DenseMarketTable) else array_payload(table.values(),target)
                timestamps, rows = _validate_payload(payload,target)
                # Existing loaders share one canonical Python grid across all
                # symbols/tables. Preserve it instead of duplicating a long
                # tuple of Python integers for every candidate and table.
                keys = table.timestamps if isinstance(table,DenseMarketTable) and isinstance(
                    table.timestamps,tuple) else tuple(map(int,timestamps))
                if not numpy.array_equal(timestamps,keys):
                    raise ValueError('Streaming table timestamp keys differ from its row openings')
                if self.timestamps is None:
                    self.timestamps = keys
                    if (not keys or any(type(stamp) is not int for stamp in keys) or keys[0]%step or
                            any(right-left!=step for left,right in zip(keys,keys[1:]))):
                        raise ValueError('Streaming market requires contiguous canonical raw timestamps')
                if keys!=self.timestamps:
                    raise ValueError('Streaming market tables must have the same complete timestamp grid')
                if target=='kline' and (not numpy.array_equal(rows[:,1],timestamps+step-1) or
                                        bool(numpy.any(rows[:,-2]==0))):
                    raise ValueError('Streaming decisions require completed canonical raw bars')
                self.raw[symbol][target] = DenseMarketTable(self.timestamps,rows,timestamps)
            if 'kline' not in self.raw[symbol] or (include_depth and 'depth' not in self.raw[symbol]):
                raise ValueError('Streaming market is missing required kline or depth input')
        self.shape = (len(self.symbols),len(self.timestamps),4)
        self.feature_count = next(iter(widths))
        self.workspace_bytes = max_bytes//2
        scalar_bytes = 8 if precision==64 else 4
        price_bytes = 8 if self.price_dtype==torch.float64 else 4
        self.output_bytes_per_row = len(self.symbols)*((4+(13 if include_depth else 0))*price_bytes+self.feature_count*scalar_bytes+
                                                       (3*price_bytes if partial_limit_fills else 0))+8
        # Reserve separate space for the returned history and the next prepared
        # chunk's staging/aggregation/continuation workspace. Kernels retain
        # their existing, stricter per-module IVP/NNA/lookback budget checks.
        from ..simulation.gpu.analysis import _TABLE_COLUMNS
        self.input_bytes_per_row = sum((sum(_TABLE_COLUMNS[name] for name in tables)*3+self.feature_count+4)*
            (8 if precision==64 or self.price_dtype==torch.float64 else 4)
            for symbol,tables in self.raw.items())
        self._iteration_lock = threading.Lock()

    @staticmethod
    def _layers(engine):
        pending, seen = [engine] if engine is not None else [], set()
        while pending:
            layer = pending.pop()
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            yield layer
            state = vars(layer)
            pending.extend(state[name] for name in ('inputs','nna') if state.get(name) is not None)

    def _capacity(self, chunk_bars, engine=None):
        from ..simulation.gpu.analysis import _REQUIRED, _TABLE_COLUMNS
        capacity = min(chunk_bars, self.shape[1])
        if capacity*self.input_bytes_per_row > self.workspace_bytes or capacity*self.output_bytes_per_row > self.max_bytes-self.workspace_bytes:
            raise MemoryError('Requested chunkBars='+str(chunk_bars)+' exceeds streaming market memory budget; reduce gpuWorkload.chunkBars and rerun')
        # NNA and combined producers expand their dependency-only feature
        # columns. Inspect the actual fresh session before allocating histories;
        # their nested input engines may have smaller, separately bounded space.
        estimates = []
        for layer in self._layers(engine):
            state = vars(layer)
            selected, budget = state.get('features'), state.get('max_bytes')
            if not isinstance(selected,dict) or type(budget) is not int:
                continue
            for symbol,features in selected.items():
                required = {'kline'}
                for feature in features:
                    required.update(_REQUIRED.get(feature.analysis,('kline',)) if feature.source=='indicator' else
                                    (feature.source,) if feature.source in _TABLE_COLUMNS else ())
                if not required.issubset(self.raw[symbol]):
                    raise ValueError('Streaming market lacks required inputs for '+symbol+': '+str(sorted(required-set(self.raw[symbol]))))
            estimate = sum((sum(_TABLE_COLUMNS[name] for name in self.raw[symbol])*3+len(features)+4)*
                (8 if self.precision==64 or state.get('price_dtype')==torch.float64 else 4)
                for symbol,features in selected.items())
            estimates.append(estimate)
            if capacity*estimate > budget:
                raise MemoryError('Requested chunkBars='+str(chunk_bars)+' exceeds streaming dependency memory budget; reduce gpuWorkload.chunkBars and rerun')
        if estimates:
            if capacity*sum(estimates) > self.workspace_bytes:
                raise MemoryError('Requested chunkBars='+str(chunk_bars)+' exceeds streaming workspace budget; reduce gpuWorkload.chunkBars and rerun')
        if capacity<min(2,self.shape[1]):
            raise MemoryError('The first streaming market chunk requires two rows within its memory budget')
        return capacity

    def _engine(self):
        options = dict(models=self.models,analysis_parameters=self.analysis_parameters,precision=self.precision,
                       device=self.device,max_bytes=self.workspace_bytes,include_depth=self.include_depth,
                       engine_precision=self.engine_precision, workload=self.workload)
        if self.has_combined:
            from ..simulation.gpu.streaming_combined import CombinedStreamingAnalysis
            return CombinedStreamingAnalysis(self.precisions,self.features,configuration=self.combined,
                                             registry=self.registry,**options)
        from ..simulation.gpu.streaming import StreamingAnalysis
        return StreamingAnalysis(self.precisions,self.features,**options)

    def iter_chunks(self, *, chunk_bars=30*1440, should_stop=None):
        """Yield nonoverlapping, bounded histories; reset analysis on each call."""
        if type(chunk_bars) is not int or chunk_bars<1:
            raise ValueError('Streaming chunk_bars must be a positive integer')
        capacity = self._capacity(chunk_bars)
        if not self._iteration_lock.acquire(blocking=False):
            raise RuntimeError('Streaming market iterations cannot run concurrently or recursively')
        engine = None
        prepared = None
        owner_thread = threading.current_thread()
        def check_stop():
            if threading.current_thread() is not owner_thread:
                raise RuntimeError('Streaming market iteration cannot move between threads')
            if should_stop is not None and should_stop():
                from .parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
        try:
            check_stop()
            engine = self._engine()
            capacity = self._capacity(capacity,engine)
            for begin in range(0,self.shape[1],capacity):
                check_stop()
                end = min(begin+capacity,self.shape[1])
                keys = self.timestamps[begin:end]
                raw = {symbol:{target:DenseMarketTable(keys,table.rows[begin:end],table.timestamp_array[begin:end])
                    for target,table in tables.items()} for symbol,tables in self.raw.items()}
                if self.has_combined:
                    prepared = engine.prepare(raw,should_stop=should_stop)
                else:
                    prepared = engine.prepare(raw)
                check_stop()
                if (prepared.symbols!=self.symbols or prepared.timestamps!=keys or
                        tuple(prepared.prices.shape)!=(len(self.symbols),end-begin,4) or
                        tuple(prepared.features.shape)!=(len(self.symbols),end-begin,self.feature_count)):
                    raise ValueError('Streaming analysis changed its symbol, timestamp or feature contract')
                from ..simulation.gpu.streaming_work import stage_values
                prepared.cuda_timestamps = stage_values(keys,dtype=torch.int64,device=prepared.prices.device)
                prepared.liquidity = None
                if self.partial_limit_fills:
                    packed = torch.empty((len(self.symbols),end-begin,3),dtype=self.price_dtype,pin_memory=True)
                    rows = packed.numpy()
                    for index,symbol in enumerate(self.symbols):
                        rows[index] = raw[symbol]['kline'].rows[:,(7,9,12)]
                    prepared.liquidity = packed.to(prepared.prices.device,non_blocking=True)
                    del packed, rows
                yield prepared
                # No full completed history survives into the next prepare.
                # Streaming exposes depth as an output attribute, independently
                # of its finite recurrence state; release that reference too.
                for layer in self._layers(engine):
                    if 'depth' in vars(layer):
                        layer.depth = None
                prepared = raw = None
        finally:
            prepared = None
            try:
                if engine is not None:
                    engine.clear()
            finally:
                self._iteration_lock.release()
