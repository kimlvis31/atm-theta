"""Permanent archive-backed 17-module replay; invoked by the opt-in regression runner.

The primary replay serves DATAMANAGER from the immutable market archive.
Separate short timing calibration wraps existing calls without changing their
arguments, outputs, execution order or calculations.
Directories are supplied by the caller; artifacts are retained on failure.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[2]


class BufferTimingCalibration:
    """Opt-in observation only; never installed during primary measurements.

    Events surround the existing wait_event call without introducing a fence.
    Resolution occurs once, after the short cases have finished. The optional
    profiler retains its bounded calibration trace in RAM, never on disk.
    """
    def __init__(self, *, profile=False, calibration=True):
        if profile and not calibration:
            raise ValueError('CUPTI profiling is restricted to the short calibration')
        self.calibration = calibration
        self.profile = profile
        self.waits, self.host = [], defaultdict(list)
        self.errors, self.patches = [], []
        self.profiler = None
        self.event_limit = 4096

    def __enter__(self):
        import torch
        from concurrent.futures import Future
        from unittest import mock
        from research.core.optimization.streaming_market_analysis import _AheadMarketChunks
        from research.core.simulation.gpu_replay import Simulation as Replay
        from research.core.simulation.gpu.engine import GPUSimulator
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the short timing calibration')
        torch.cuda.synchronize()
        self.started = time.perf_counter()
        if self.profile:
            try:
                activities = torch.profiler.supported_activities()
                if torch.profiler.ProfilerActivity.CUDA not in activities:
                    raise RuntimeError('CUDA/CUPTI profiler activity is unavailable')
                configuration = None
                try:
                    configuration = torch._C._profiler._ExperimentalConfig(profile_all_threads=True)
                except (AttributeError,TypeError) as error:
                    self.errors.append('Worker-thread profiling configuration unsupported: '+str(error))
                self.profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False,
                    with_stack=False,experimental_config=configuration)
                self.profiler.__enter__()
            except Exception as error:
                self.errors.append('Profiler unavailable: '+type(error).__name__+': '+str(error))
                self.profiler = None
        def install(owner,name,replacement):
            patch = mock.patch.object(owner,name,replacement)
            try:
                patch.start()
            except BaseException:
                for active in reversed(self.patches):
                    active.stop()
                if self.profiler is not None:
                    self.profiler.__exit__(*sys.exc_info())
                raise
            self.patches.append(patch)
        original_wait = torch.cuda.Stream.wait_event
        @wraps(original_wait)
        def wait(stream,event):
            frame = sys._getframe(1)
            caller, module = frame.f_code.co_name, frame.f_globals.get('__name__','')
            role = None
            if module.endswith('gpu_replay'):
                role = {'__consumeGPUBuffer':'analysis_ready', '__prepareGPUBuffer':'buffer_reuse'}.get(caller)
            elif module.endswith('streaming_market_analysis') and caller=='__next__':
                role = 'analysis_ready'
            if role is None or len(self.waits)>=self.event_limit:
                return original_wait(stream,event)
            before,after = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            before.record(stream)
            result = original_wait(stream,event)
            after.record(stream)
            self.waits.append((role,before,after))
            return result
        install(torch.cuda.Stream,'wait_event',wait)
        def host_wrapper(original,label,only_replay=False):
            @wraps(original)
            def observed(instance,*args,**kwargs):
                if only_replay and sys._getframe(1).f_code.co_name!='__processGPUDoubleChunk':
                    return original(instance,*args,**kwargs)
                begin = time.perf_counter()
                try:
                    return original(instance,*args,**kwargs)
                finally:
                    self.host[label].append(time.perf_counter()-begin)
            return observed
        install(_AheadMarketChunks,'__next__',host_wrapper(_AheadMarketChunks.__next__,'search_next_host'))
        install(Future,'result',host_wrapper(Future.result,'simulation_future_result_host',True))
        def stage_wrapper(original,stage):
            @wraps(original)
            def observed(instance,*args,**kwargs):
                if self.profiler is None:
                    return original(instance,*args,**kwargs)
                with torch.profiler.record_function('ATM.calibration.'+stage):
                    return original(instance,*args,**kwargs)
            return observed
        if self.profiler is not None:
            for owner,name,stage in ((Replay,'_Simulation__prepareGPUReplay','analysis'),
                                     (_AheadMarketChunks,'_produce','analysis'),
                                     (GPUSimulator,'evaluate','trading')):
                install(owner,name,stage_wrapper(getattr(owner,name),stage))
        return self

    @staticmethod
    def _merged(intervals):
        result = []
        for begin,end in sorted(intervals):
            if result and begin<=result[-1][1]:
                result[-1][1] = max(result[-1][1],end)
            else:
                result.append([begin,end])
        return result

    def _kernel_overlap(self):
        """Attribute actual device kernel intervals by CUPTI correlation IDs.

        Kineto correlation access differs across Torch builds. Missing fields,
        worker CPU scopes or CUDA activity make attribution unavailable; never
        substitute CUDA stream spans for kernel execution intervals.
        """
        if self.profiler is None:
            return dict(available=False,reason='CUDA profiler unavailable or not requested')
        try:
            events = self.profiler.profiler.kineto_results.events()
            if len(events)>200000:
                return dict(available=False,reason='Short calibration exceeded 200000-event analysis limit',events=len(events))
            cpu = [event for event in events if str(event.device_type()).split('.')[-1]=='CPU']
            scopes = [event for event in cpu if event.name() in ('ATM.calibration.analysis','ATM.calibration.trading')]
            linked = {event.correlation_id():event for event in cpu if event.correlation_id()}
            intervals = dict(analysis=[],trading=[])
            total = unmatched = 0
            for event in events:
                if str(event.device_type()).split('.')[-1]!='CUDA':
                    continue
                name = event.name().lower()
                if ('memcpy' in name or 'memset' in name or 'event sync' in name or
                        'stream wait' in name or 'context sync' in name):
                    continue
                total += 1
                launch = linked.get(event.linked_correlation_id())
                containing = [] if launch is None else [scope for scope in scopes if
                    scope.start_thread_id()==launch.start_thread_id() and
                    scope.start_ns()<=launch.start_ns() and
                    launch.start_ns()+launch.duration_ns()<=scope.start_ns()+scope.duration_ns()]
                if not containing:
                    unmatched += 1
                    continue
                scope = min(containing,key=lambda item:item.duration_ns())
                intervals[scope.name().rsplit('.',1)[-1]].append((event.start_ns(),event.start_ns()+event.duration_ns()))
            analysis,trading = self._merged(intervals['analysis']),self._merged(intervals['trading'])
            a=b=overlap=0
            while a<len(analysis) and b<len(trading):
                overlap += max(0,min(analysis[a][1],trading[b][1])-max(analysis[a][0],trading[b][0]))
                if analysis[a][1]<trading[b][1]: a+=1
                else: b+=1
            available = bool(analysis and trading)
            return dict(available=available, attributed_kernel_intersection_ms=overlap/1e6 if available else None,
                complete_kernel_intersection_ms=overlap/1e6 if available and not unmatched else None,
                analysis_kernel_union_ms=sum(end-begin for begin,end in analysis)/1e6,
                trading_kernel_union_ms=sum(end-begin for begin,end in trading)/1e6,
                cuda_kernel_events=total,unattributed_kernel_events=unmatched,trace_events=len(events),
                analysis_scope_threads=sorted({scope.start_thread_id() for scope in scopes if scope.name().endswith('.analysis')}),
                trading_scope_threads=sorted({scope.start_thread_id() for scope in scopes if scope.name().endswith('.trading')}),
                complete_attribution=unmatched==0, excludes='CUDA memcpy/memset and host/runtime intervals',
                interpretation='Intersection of attributed actual kernels; a lower bound when any CUDA kernel is unattributed',
                reason=None if analysis and trading else 'Both analysis and trading kernel attribution require recorded worker CPU scopes and CUPTI links')
        except Exception as error:
            return dict(available=False,reason='Kineto correlation data unavailable: '+type(error).__name__+': '+str(error))

    def __exit__(self,*exc):
        import torch
        for patch in reversed(self.patches):
            patch.stop()
        try:
            torch.cuda.synchronize()
        except Exception as error:
            self.errors.append('Final CUDA synchronization failed: '+str(error))
        if self.profiler is not None:
            try:
                self.profiler.__exit__(*exc)
            except Exception as error:
                self.errors.append('Profiler finalization failed: '+str(error))
        gpu = defaultdict(list)
        for role,before,after in self.waits:
            try:
                gpu[role].append(before.elapsed_time(after))
            except Exception as error:
                self.errors.append('CUDA event resolution failed: '+str(error))
        for role in ('analysis_ready','buffer_reuse'):
            gpu.setdefault(role,[])
        for role in ('search_next_host','simulation_future_result_host'):
            self.host.setdefault(role,[])
        self.report = dict(calibration_only=self.calibration,primary_measurement_comparable=False,
            wall_seconds=time.perf_counter()-self.started,
            stream_waits={role:dict(calls=len(values),total_ms=sum(values),max_ms=max(values,default=None),samples_ms=values)
                          for role,values in gpu.items()},
            host_waits={role:dict(calls=len(values),total_seconds=sum(values),max_seconds=max(values,default=None),samples_seconds=values)
                        for role,values in self.host.items()},
            kernel_overlap=self._kernel_overlap(),errors=self.errors,
            event_limit=self.event_limit,event_limit_reached=len(self.waits)>=self.event_limit,
            notes=['CUDA event differences measure stream-side dependency waiting plus event overhead, not busy kernels.',
                   'Host next()/Future.result spans include dispatch overhead and blocking, independently of stream waiting.',
                   'Optimization allocates new chunk outputs; allocator record_stream owns lifetime, so no explicit buffer-reuse wait exists there.',
                   'Only CUPTI-attributed device kernel intervals establish actual analysis/trading kernel intersection.',
                   'Profiler is confined to short existing cases, kept in RAM and never enabled for primary regression runs.'])
        return False


class RealTransitionSampleComplete(BaseException):
    """Stop only the separate calibration after one real buffer transition."""


class RealTransitionUnavailable(BaseException):
    """Abort calibration before it can become a full benchmark run."""


class RealTransitionKernelCalibration(BufferTimingCalibration):
    """Capture one real 1-day transition, with no changes to workload math.

    The first analysis chunk is prepared with collection disabled. Simulation
    collection starts immediately before the existing second-chunk dispatch;
    search collection starts at the first ready wait, before the producer is
    released. Normal cleanup joins the single successor before trace parsing.
    CUDA activity alone is the default, bounding trace size and CPU overhead.
    """
    def __init__(self, phase, *, cpu_scopes=False):
        if phase not in ('gpu1','search1'):
            raise ValueError('Real transition calibration accepts only gpu1/search1')
        super().__init__()
        self.phase, self.cpu_scopes = phase, cpu_scopes
        self.local = threading.local()
        self.kernel_roles = defaultdict(set)
        self.native_stream_roles = defaultdict(set)
        self.trade_target = 1
        self.trade_calls = 0
        self.completed = False
        self.diagnostics = None

    def _start_profile(self):
        if self.profiler is not None:
            return
        self.profiler = self.pending_profiler
        try:
            self.profiler.__enter__()
        except Exception as error:
            self.profiler = None
            raise RealTransitionUnavailable('CUPTI collection could not start: '+str(error)) from error

    def __enter__(self):
        import torch
        from unittest import mock
        from research.core.simulation.gpu_replay import Simulation as Replay
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.runtime import _Kernel
        from research.core.optimization.parameter_optimizer import SimulationObjective
        from research.core.optimization.streaming_market_analysis import _AheadMarketChunks
        self.started = time.perf_counter()
        if not torch.cuda.is_available() or torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RealTransitionUnavailable('CUDA/CUPTI activity is unavailable; no workload was started')
        activities = [torch.profiler.ProfilerActivity.CUDA]
        configuration = None
        if self.cpu_scopes:
            activities.append(torch.profiler.ProfilerActivity.CPU)
            try:
                configuration = torch._C._profiler._ExperimentalConfig(profile_all_threads=True)
            except (AttributeError,TypeError) as error:
                self.errors.append('Worker CPU scope profiling unsupported: '+str(error))
        self.pending_profiler = torch.profiler.profile(activities=activities,experimental_config=configuration,
            record_shapes=False,profile_memory=False,with_stack=False)
        def install(owner,name,replacement):
            patch = mock.patch.object(owner,name,replacement)
            try:
                patch.start()
            except BaseException:
                for active in reversed(self.patches): active.stop()
                raise
            self.patches.append(patch)
        def stage(original,role):
            @wraps(original)
            def observed(instance,*args,**kwargs):
                previous = getattr(self.local,'role',None)
                self.local.role = role
                try:
                    if self.profiler is not None and self.cpu_scopes:
                        with torch.profiler.record_function('ATM.real.'+role):
                            result = original(instance,*args,**kwargs)
                    else:
                        result = original(instance,*args,**kwargs)
                finally:
                    self.local.role = previous
                if role=='trading' and self.profiler is not None:
                    self.trade_calls += 1
                    if self.phase=='search1' and self.trade_calls>=self.trade_target:
                        self.completed = True
                        raise RealTransitionSampleComplete('One real search chunk consumed while its successor was prepared')
                return result
            return observed
        original_chunk = Replay._Simulation__processGPUChunk
        @wraps(original_chunk)
        def chunk(instance,*args,**kwargs):
            diagnostics = instance.getGPUBufferDiagnostics()
            if self.phase=='gpu1' and diagnostics.get('actual')!=2:
                self.diagnostics = diagnostics
                raise RealTransitionUnavailable('Simulation selected one buffer; no two-buffer transition exists')
            return original_chunk(instance,*args,**kwargs)
        original_double = Replay._Simulation__processGPUDoubleChunk
        @wraps(original_double)
        def double(instance,*args,**kwargs):
            sampling = self.phase=='gpu1' and getattr(instance,'_Simulation__gpuPending',None) is not None
            if sampling:
                self._start_profile()
            result = original_double(instance,*args,**kwargs)
            if sampling:
                self.diagnostics = instance.getGPUBufferDiagnostics()
                self.completed = self.diagnostics.get('overlap_count',0)>0
                if not self.completed:
                    raise RealTransitionUnavailable('Simulation fell back before an overlapping transition')
                raise RealTransitionSampleComplete('One real simulation transition completed')
            return result
        original_wait = torch.cuda.Stream.wait_event
        @wraps(original_wait)
        def wait(stream,event):
            frame = sys._getframe(1)
            if (self.phase=='search1' and frame.f_code.co_name=='__next__' and
                    frame.f_globals.get('__name__','').endswith('streaming_market_analysis') and
                    frame.f_locals['self'].consumed==0):
                self._start_profile()
            return original_wait(stream,event)
        def objective_stage(original,family):
            @wraps(original)
            def observed(instance,*args,**kwargs):
                if self.phase=='search1':
                    self.diagnostics = instance.last_stream_diagnostics
                    if self.diagnostics.get('selected_buffer_count')!=2:
                        raise RealTransitionUnavailable('Search selected one buffer; no two-buffer transition exists')
                    self.trade_target = len(args[1]) if family else 1
                return original(instance,*args,**kwargs)
            return observed
        original_kernel = _Kernel.__call__
        @wraps(original_kernel)
        def kernel(instance,*args,**kwargs):
            role = getattr(self.local,'role',None)
            if role=='trading' and self.profiler is None:
                raise RealTransitionUnavailable('Collection did not activate before trading; refusing a full unprofiled run')
            result = original_kernel(instance,*args,**kwargs)
            if self.profiler is not None and role in ('analysis','trading'):
                self.kernel_roles[instance.name].add(role)
                stream = torch.cuda.current_stream(instance.device)
                self.native_stream_roles[(instance.device,int(stream.cuda_stream))].add(role)
            return result
        install(Replay,'_Simulation__processGPUChunk',chunk)
        install(Replay,'_Simulation__processGPUDoubleChunk',double)
        install(Replay,'_Simulation__prepareGPUReplay',stage(Replay._Simulation__prepareGPUReplay,'analysis'))
        install(_AheadMarketChunks,'_produce',stage(_AheadMarketChunks._produce,'analysis'))
        install(GPUSimulator,'evaluate',stage(GPUSimulator.evaluate,'trading'))
        install(torch.cuda.Stream,'wait_event',wait)
        install(SimulationObjective,'_evaluate_family',objective_stage(SimulationObjective._evaluate_family,True))
        install(SimulationObjective,'_evaluate_chunks',objective_stage(SimulationObjective._evaluate_chunks,False))
        install(_Kernel,'__call__',kernel)
        return self

    def _kernel_overlap(self):
        if self.profiler is None:
            return dict(available=False,reason='No real two-buffer transition was collected')
        try:
            events = self.profiler.profiler.kineto_results.events()
            if len(events)>200000:
                return dict(available=False,reason='Single-transition trace exceeded the 200000-event parsing limit',trace_events=len(events))
            cpu = [event for event in events if str(event.device_type()).split('.')[-1]=='CPU']
            scopes = [event for event in cpu if event.name() in ('ATM.real.analysis','ATM.real.trading')]
            linked = {event.correlation_id():event for event in cpu if event.correlation_id()}
            kernels,anchors = [],defaultdict(set)
            for event in events:
                if str(event.device_type()).split('.')[-1]!='CUDA': continue
                name = event.name()
                lower = name.lower()
                if any(marker in lower for marker in ('memcpy','memset','event sync','stream wait','context sync')): continue
                identity = int(event.device_index()),int(event.device_resource_id())
                role = None
                launch = linked.get(event.linked_correlation_id())
                containing = [] if launch is None else [scope for scope in scopes if
                    scope.start_thread_id()==launch.start_thread_id() and scope.start_ns()<=launch.start_ns() and
                    launch.start_ns()+launch.duration_ns()<=scope.start_ns()+scope.duration_ns()]
                if containing:
                    role = min(containing,key=lambda scope:scope.duration_ns()).name().rsplit('.',1)[-1]
                observed = self.kernel_roles.get(name,set())
                if role is None and len(observed)==1:
                    role = next(iter(observed))
                if role is not None: anchors[identity].add(role)
                kernels.append((event,identity,role))
            core = [(event.start_ns(),event.start_ns()+event.duration_ns()) for event,_,role in kernels
                    if role=='trading' and event.name() in ('simulate_candidates','finish_account_history')]
            if not core:
                return dict(available=False,reason='CUPTI did not expose an observed core trading kernel',
                    trace_events=len(events),observed_custom_kernel_roles={name:sorted(roles) for name,roles in self.kernel_roles.items()})
            begin,end = min(start for start,_ in core),max(stop for _,stop in core)
            analysis_evidence = sum(role=='analysis' or (role is None and anchors[identity]=={'analysis'})
                                    for _,identity,role in kernels)
            intervals = dict(analysis=[],trading=[])
            unmatched,streams = Counter(),defaultdict(Counter)
            excluded = named = inferred = 0
            for event,identity,role in kernels:
                start,stop = max(begin,event.start_ns()),min(end,event.start_ns()+event.duration_ns())
                if stop<=start:
                    excluded += 1
                    continue
                streams[identity]['kernel_events'] += 1
                if role is None and len(anchors[identity])==1:
                    role = next(iter(anchors[identity]))
                    inferred += 1
                elif role is not None:
                    named += 1
                if role is None:
                    unmatched[event.name()] += 1
                    streams[identity]['unmatched'] += 1
                    continue
                intervals[role].append((start,stop))
                streams[identity][role] += 1
            analysis,trading = self._merged(intervals['analysis']),self._merged(intervals['trading'])
            a=b=overlap=0
            while a<len(analysis) and b<len(trading):
                overlap += max(0,min(analysis[a][1],trading[b][1])-max(analysis[a][0],trading[b][0]))
                if analysis[a][1]<trading[b][1]: a+=1
                else: b+=1
            available = bool(analysis_evidence and core)
            return dict(available=available,attributed_kernel_intersection_ms=overlap/1e6 if available else None,
                complete_kernel_intersection_ms=overlap/1e6 if available and not unmatched else None,
                complete_attribution=not unmatched,unattributed_kernel_events=sum(unmatched.values()),
                attributed_analysis_kernel_events_in_sample=analysis_evidence,
                unmatched_kernel_name_samples=dict(unmatched.most_common(16)),trace_events=len(events),
                setup_or_outside_trading_envelope_kernel_events=excluded,scoped_or_observed_name_events=named,
                unique_stream_attributed_events=inferred,
                streams=[dict(device=device,cupti_stream_id=stream,anchor_roles=sorted(anchors[(device,stream)]),**counts)
                    for (device,stream),counts in streams.items()],
                method='CUPTI device_resource_id, matched CPU scopes or actually observed unambiguous custom-kernel names, then single-role stream anchors',
                interpretation='Calibration-only intersection; unmatched device kernels make it a lower bound. CUDA native stream handles are never equated with CUPTI stream IDs.',
                excludes='Memcpy/memset/synchronization activity and device work outside the sampled core-trading envelope')
        except Exception as error:
            return dict(available=False,reason='CUPTI stream attribution unsupported: '+type(error).__name__+': '+str(error))

    def __exit__(self,*exc):
        super().__exit__(*exc)
        self.report.pop('wall_seconds',None)
        self.report.pop('stream_waits',None)
        self.report.pop('host_waits',None)
        self.report.pop('event_limit',None)
        self.report.pop('event_limit_reached',None)
        self.report.update(real_workload=True,phase=self.phase,one_transition_completed=self.completed,
            trade_calls=self.trade_calls,trade_calls_in_first_chunk=self.trade_target,buffer_diagnostics=self.diagnostics,
            cpu_scopes_requested=self.cpu_scopes,performance_claim=False,correctness_run_complete=False,
            collection_bound='One real trading chunk and one successor analysis chunk; CUDA activities only by default',
            observed_custom_kernel_roles={name:sorted(roles) for name,roles in self.kernel_roles.items()},
            native_submission_streams=[dict(device=device,native_handle=stream,roles=sorted(roles))
                for (device,stream),roles in self.native_stream_roles.items()],
            notes=['The exact fixed regression inputs, model, candidates and calculations are reused; the calibration intentionally stops after one real transition.',
                   'First-buffer preparation is outside collection; only its successor and the first trading chunk are sampled.',
                   'Default CUDA-only collection avoids CPU operator traces. Optional CPU scopes add correlation evidence.',
                   'This is neither a completed parity run nor a performance benchmark. No speed or throughput claim follows from these kernel intervals.',
                   'Trace stays in memory; only bounded attribution summaries are saved. Setup/report work outside the core-trading envelope is excluded.'])
        return False


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_value(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(_json_value(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _directory(path):
    path = Path(path).resolve(strict=True)
    root = Path(__file__).resolve().parent
    if not path.is_dir() or path == root or not path.is_relative_to(root):
        raise ValueError('Use a pre-created directory strictly below tests/research')
    if any(part.is_symlink() for part in (Path(path), *Path(path).parents)):
        raise ValueError('Regression directories must not traverse symlinks')
    return path


class _ArchiveIPC:
    def __init__(self, market, native):
        self.market, self.native = market, native

    def sendFAR(self, **kwargs):
        target = self.market if kwargs['targetProcess'] == 'DATAMANAGER' else self.native
        return target.sendFAR(**kwargs)

    def processFARRs(self):
        self.market.processFARRs()
        self.native.processFARRs()

    def cancelFAR(self, requestID):
        self.market.cancelFAR(requestID)


class _Measurements:
    """Read-only local-event counts and sampled process memory, with no wrappers."""
    def __init__(self):
        self.calls, self.seconds = Counter(), Counter()
        self.active = defaultdict(list)
        self.peak_rss = self.peak_private = 0
        self.private_kind = None
        self.stop_event = threading.Event()
        self.slot = None
        self.errors = []
        self.grouped_launches = defaultdict(Counter)
        self.module_kernels = Counter()
        self.module_kernel_jobs = defaultdict(Counter)
        self.module_requests = Counter()
        self.inference_batches = Counter()
        self.initial_rss = self.initial_private = 0

    def sample(self):
        try:
            info = self.process.memory_full_info()
            self.peak_rss = max(self.peak_rss, info.rss)
            self.private_kind = 'private' if hasattr(info, 'private') else 'uss' if hasattr(info, 'uss') else None
            if self.private_kind:
                self.peak_private = max(self.peak_private, getattr(info, self.private_kind))
        except Exception as error:
            self.errors.append(type(error).__name__ + ': ' + str(error))

    def _sample_loop(self):
        while not self.stop_event.wait(.05):
            self.sample()

    def __enter__(self):
        import psutil
        from common.market_analysis import analyzers
        from common.neural_networks.inference import _InferenceModel
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu.runtime import _Kernel
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        from research.core.simulation.nna_inference import ResearchInferenceModel
        from research.core.simulation.gpu.indicator_batch import launch_batch_kernel, advance_many, preview_many
        from research.core.simulation.gpu.streaming_work import _ivp_results
        from research.core.simulation.gpu.streaming_ivp import _run_group
        self.process = psutil.Process()
        self.sample()
        self.initial_rss, self.initial_private = self.peak_rss, self.peak_private
        self.thread = threading.Thread(target=self._sample_loop, name='RegressionMemory', daemon=True)
        self.thread.start()
        def code(function):
            # Class-level diagnostic wrappers expose __wrapped__. Monitoring
            # must attach only to the original argument-bearing frame, once.
            return inspect.unwrap(function).__code__
        self.codes = {code(entry['FN_GENERATE']): 'cpu.' + name for name, entry in analyzers.ANALYSES.items()}
        self.codes.update({code(AnalysisCache.get): 'gpu.cache', code(IndicatorContinuation.advance): 'gpu.advance',
            code(StreamingIVP.advance): 'gpu.ivp', code(GPUSimulator.evaluate): 'gpu.evaluate',
            code(ResearchInferenceModel.forward): 'nna.forward.research', code(_InferenceModel.forward): 'nna.forward.original',
            code(_Kernel.__call__): 'gpu.kernel', code(launch_batch_kernel): 'gpu.grouped',
            code(_run_group): 'gpu.grouped.ivp', code(advance_many): 'gpu.requests',
            code(preview_many): 'gpu.requests', code(_ivp_results): 'gpu.requests.ivp'})
        monitor = sys.monitoring
        self.slot = next((slot for slot in range(5, -1, -1) if monitor.get_tool(slot) is None), None)
        if self.slot is None:
            self.__exit__(None, None, None)
            raise RuntimeError('No sys.monitoring slot for regression measurement')
        monitor.use_tool_id(self.slot, 'Regression actual calls')
        self.thread_id = threading.get_ident()
        monitor.register_callback(self.slot, monitor.events.PY_START, self.enter)
        monitor.register_callback(self.slot, monitor.events.PY_RETURN, self.leave)
        for code in self.codes:
            monitor.set_local_events(self.slot, code, monitor.events.PY_START | monitor.events.PY_RETURN)
        return self

    def enter(self, code, offset):
        label = self.codes[code]
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is not None:
            values = frame.f_locals
            if label.startswith('nna.forward.'):
                self.inference_batches[int(values['inputData'].shape[0])] += 1
            if label in ('gpu.requests','gpu.requests.ivp'):
                for request in values['requests']:
                    self.module_requests[getattr(request[0],'analysis','IVP')] += 1
            if label in ('gpu.grouped', 'gpu.grouped.ivp'):
                module = values.get('code', 'IVP')
                count = len(values['jobs'] if label == 'gpu.grouped' else values['requests'])
                self.grouped_launches[module][count] += 1
                label += '.'+module
            if label == 'gpu.kernel':
                parent = frame.f_back
                while parent is not None:
                    if parent.f_code.co_name in ('_launch_serial', '_launch_parallel'):
                        module = parent.f_locals['code']
                        self.module_kernels[module] += 1
                        self.module_kernel_jobs[module][len(parent.f_locals['jobs'])] += 1
                        break
                    if parent.f_code.co_name == '_run_group' and parent.f_globals.get('__name__','').endswith('streaming_ivp'):
                        self.module_kernels['IVP'] += 1
                        self.module_kernel_jobs['IVP'][len(parent.f_locals['requests'])] += 1
                        break
                    parent = parent.f_back
            if label == 'gpu.cache':
                label += '.' + str(values.get('analysisType'))
            elif label in ('gpu.advance', 'gpu.kernel'):
                label += '.' + str(getattr(values.get('self'), 'analysis' if label == 'gpu.advance' else 'name', 'unknown'))
        self.calls[label] += 1
        self.active[(threading.get_ident(),code)].append((label, time.perf_counter()))

    def leave(self, code, offset, result):
        key = threading.get_ident(),code
        if self.active[key]:
            label, started = self.active[key].pop()
            self.seconds[label] += time.perf_counter() - started

    def __exit__(self, *args):
        if self.slot is not None:
            monitor = sys.monitoring
            for code in self.codes:
                monitor.set_local_events(self.slot, code, 0)
            monitor.register_callback(self.slot, monitor.events.PY_START, None)
            monitor.register_callback(self.slot, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(self.slot)
            self.slot = None
        self.stop_event.set()
        self.thread.join()
        self.sample()

    def result(self):
        return dict(peak_rss_mib=self.peak_rss/2**20,
            peak_private_mib=self.peak_private/2**20 if self.private_kind else None,
            private_measurement=self.private_kind, memory_sampling_seconds=.05,
            initial_rss_mib=self.initial_rss/2**20, initial_private_mib=self.initial_private/2**20,
            grouped_launches={code:dict(histogram) for code,histogram in self.grouped_launches.items()},
            module_kernel_calls=dict(self.module_kernels),
            module_kernel_jobs={code:dict(histogram) for code,histogram in self.module_kernel_jobs.items()},
            module_requests=dict(self.module_requests), inference_batch_rows=dict(self.inference_batches),
            calls=dict(self.calls), call_seconds=dict(self.seconds), measurement_errors=self.errors,
            timing_note='Host-call elapsed spans include asynchronous submission and possible blocking; nested spans overlap. These callbacks do not measure CUDA execution time.',
            kernel_count_scope='Host _Kernel.__call__ invocations attributed through grouped indicator/IVP launch frames, including any invocation that later fails. Torch backend kernels require CUPTI.',
            grouped_launch_scope='Grouped scheduler request counts before memory-dependent partitioning; module_kernel_jobs records job counts at each observed kernel invocation.')


def _request(market):
    from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
    from research.core.cli.launch import readInput
    from gpu_full_market_config import MODEL_CODE, configureAll
    from test_gpu_analysis import STS_PARAMS
    from test_gpu_portfolio_pathfinder import _INITIAL
    request = readInput(PROJECT, 'simulation', 'example.json')
    symbols = tuple(market.markets)
    start, end = market.start, market.start + market.bars*60
    request.update(simulationRange=[start, end], considerSlippage=True, inferencePrecision=32)
    asset = request['assets']['USDT']
    asset.update(initialWalletBalance=_INITIAL, allocationRatio=1, _positionSymbols=list(symbols),
        _positionSymbols_crossed=list(symbols[::2]), _positionSymbols_isolated=list(symbols[1::2]))
    position = request['positions'].pop('BTCUSDT')
    trade = request['tradeConfigurations'].pop('PASSIVE')
    trade.update(orderType='MARKET', orderOffset=None, teff_functionType='PATHFINDER', postStopLossReentry=True,
        teff_functionParams=[entry['defaultValue'] for entry in TEFFUNCTIONS_DESCRIPTORS['PATHFINDER']])
    analyses = request['currencyAnalysisConfigurations']['SMA20']
    analyses['5'] = dict(analyses['0'], SMA_Master=False, MST_Master=True, MST_0_LineActive=True, MST_0_NSamples=5)
    analyses['0'].update(SMA_Master=False, STS_Master=True, **{'STS_'+key: value for key, value in STS_PARAMS.items()})
    for symbol, digits in market.markets.items():
        isolated = symbol in asset['_positionSymbols_isolated']
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        request['positions'][symbol] = dict(position, precisions=dict(digits), tradeConfigurationCode=symbol,
            assumedRatio=1/len(symbols), weightedAssumedRatio=round(position['leverage']/len(symbols),3), isolated=isolated,
            firstOpenTSs=dict.fromkeys(targets, start), dataRanges={name:[[start,end-1]] for name in targets})
        request['tradeConfigurations'][symbol] = dict(trade, isolated=isolated)
    return configureAll(request, MODEL_CODE)


def _identity(market, request, reference_dir, *, record):
    from common.neural_networks.model_store import inferenceModelPath, loadInferenceData
    from gpu_full_market_config import MODEL_CODE
    model = inferenceModelPath(PROJECT, MODEL_CODE)
    if not model.is_file():
        raise FileNotFoundError('Install the existing fixed fixture model before running: '+str(model))
    data = loadInferenceData(PROJECT, MODEL_CODE)
    if data['neuralNetworkType'] != 'MLP' or data['nKlines'] != 8:
        raise ValueError('Expected the existing fixed eight-bar MLP fixture')
    models = reference_dir/'models'
    if record:
        models.mkdir(exist_ok=True)
    saved = models/model.name
    if not saved.exists():
        if not record:
            raise FileNotFoundError('The reference bundle is missing its frozen model '+str(saved))
        with model.open('rb') as source, saved.open('xb') as target:
            shutil.copyfileobj(source, target)
    digest = _hash(model)
    if _hash(saved) != digest:
        raise ValueError('The model weights changed after the reference was frozen')
    sources = {}
    for relative in ('src/common/market_analysis', 'src/common/trade_core', 'src/common/trade_strat',
                     'src/common/neural_networks', 'sys/data/common/market-analysis',
                     'sys/data/common/tef_function_models', 'sys/data/common/trading_strategies'):
        for path in sorted((PROJECT/relative).rglob('*.py')):
            if path.name != 'gpu.py':
                sources[str(path.relative_to(PROJECT))] = _hash(path)
    fixture = Path(__file__).with_name('gpu_full_market_config.py')
    sources[str(fixture.relative_to(PROJECT))] = _hash(fixture)
    for path in sorted((PROJECT/'src/research/core/simulation').glob('*.py')):
        if path.name not in ('gpu_replay.py', 'nna_fp8.py'):
            sources[str(path.relative_to(PROJECT))] = _hash(path)
    manifest = getattr(market, 'manifest', None)
    if not isinstance(manifest, dict) or not manifest.get('files'):
        raise ValueError('Archive must expose its checksum-bearing manifest before replay')
    return _json_value(dict(symbols=list(market.markets), start=market.start, bars=market.bars,
        request=request, market_manifest=manifest, models={MODEL_CODE:digest}, cpu_sources=sources,
        runtime=dict(python=sys.version), warmup_runs=0, repeats=1, seed=0,
        history_policy='Original Simulation warmup within replay; archive prehistory is retained but not injected'))


def _trade_coverage(result):
    """Reconstruct flat-to-flat episodes from recorded signed totalQuantity.

    This runs after the timed replay. It never converts fill counts into an
    assumed number of round trips or infers cancellations from absent fills.
    """
    logs = result['tradeLogs']
    symbols = tuple(result['positions'])
    counts = Counter(row['positionSymbol'] for row in logs)
    days = sorted({int(row['timestamp'])//86400 for row in logs})
    quantities = dict.fromkeys(symbols, 0.)
    active, completed, forced, invalid = {}, [], [], []
    side_counts, logic_counts = Counter(), Counter()
    normal_closes = {'EXIT','CLEAR','FSLIMMED','FSLCLOSE'}
    for index, row in enumerate(logs):
        symbol, stamp = row['positionSymbol'], int(row['timestamp'])
        before, after = quantities[symbol], row['totalQuantity']
        digits = result['positions'][symbol]['precisions']['quantity']
        delta = row['quantity'] * (1 if row['side']=='BUY' else -1)
        side_counts[row['side']] += 1
        logic_counts[row['logicSource']] += 1
        if round(before+delta,digits) != after or before*after < 0:
            invalid.append(dict(index=index,symbol=symbol,timestamp=stamp,before=before,after=after,
                filled_quantity=row['quantity'],side=row['side'],reason='Signed position transition requires review'))
        if before == 0 and after != 0:
            active[symbol] = dict(symbol=symbol,entry_timestamp=stamp,entry_index=index,
                direction='LONG' if after>0 else 'SHORT',strategy=result['tradeConfigurations'][
                    result['positions'][symbol]['tradeConfigurationCode']]['teff_functionType'],
                fills=0,additional_entry_fills=0,partial_exit_fills=0,fees=0.,profit=0.)
        cycle = active.get(symbol)
        if cycle is not None:
            cycle['fills'] += 1
            cycle['fees'] += row['tradingFee']
            cycle['profit'] += row['profit']
            if before != 0 and abs(after)>abs(before):
                cycle['additional_entry_fills'] += 1
            if before != 0 and after != 0 and abs(after)<abs(before):
                cycle['partial_exit_fills'] += 1
            if after == 0:
                cycle.update(exit_timestamp=stamp,exit_index=index,exit_reason=row['logicSource'],
                    crosses_utc_day=cycle['entry_timestamp']//86400 != stamp//86400,
                    crosses_1day_boundary=(cycle['entry_timestamp']-1719792000)//86400 != (stamp-1719792000)//86400,
                    crosses_7day_boundary=(cycle['entry_timestamp']-1719792000)//604800 != (stamp-1719792000)//604800)
                (completed if row['logicSource'] in normal_closes else forced).append(cycle)
                del active[symbol]
        quantities[symbol] = after
    round_counts = Counter(row['symbol'] for row in completed)
    round_directions = Counter(row['direction'] for row in completed)
    round_strategies = Counter(row['strategy'] for row in completed)
    return dict(unit='actual tradeLogs fills plus signed flat-to-flat position episodes', records=len(logs),
        symbols_with_records=len(counts), per_symbol={symbol:counts[symbol] for symbol in symbols},
        utc_days_with_records=days, zero_trade_symbols=[symbol for symbol in symbols if not counts[symbol]],
        completed_round_trips=len(completed), symbols_with_completed_round_trips=len(round_counts),
        round_trips_by_symbol={symbol:round_counts[symbol] for symbol in symbols},
        round_trips_by_direction=dict(round_directions), round_trips_by_strategy=dict(round_strategies),
        actual_fill_sides=dict(side_counts), actual_fill_reasons=dict(logic_counts),
        completed_episodes=completed, forced_or_unknown_closed_episodes=forced,
        unfinished_episodes=list(active.values()), ending_quantities=quantities,
        transition_issues=invalid, additional_entry_fills=sum(row['additional_entry_fills'] for row in completed),
        partial_exit_fills=sum(row['partial_exit_fills'] for row in completed),
        configured_order_types=sorted({entry['orderType'] for entry in result['tradeConfigurations'].values()}),
        round_trip_reconstruction_verified=not invalid,
        field_names=sorted({key for row in logs for key in row}),
        unverified=['Individual order IDs/types, requested sizes, partial order fills and cancellations are absent from saved tradeLogs',
                    'Partial exits are position reductions, not proof of partial order execution',
                    'This fixed scenario configures MARKET orders; LIMIT execution is not exercised',
                    'End-of-test forced closure is not introduced; unfinished positions remain excluded'])


def _differences(left, right, path='result', limit=64):
    differences = []
    def visit(a, b, key):
        if len(differences) >= limit:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for field in sorted(set(a)|set(b), key=str):
                if field not in a or field not in b:
                    differences.append(dict(field=key+'.'+str(field), reason='missing field'))
                else:
                    visit(a[field], b[field], key+'.'+str(field))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                differences.append(dict(field=key, cpu_length=len(a), gpu_length=len(b)))
            for index, (x, y) in enumerate(zip(a,b)):
                visit(x,y,key+'['+str(index)+']')
        elif a != b and not (isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b)):
            item = dict(field=key,cpu=_json_value(a),gpu=_json_value(b))
            if type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b):
                item.update(absolute_error=abs(b-a), relative_error_percent=None if a==0 else abs((b-a)/a)*100)
            differences.append(item)
    visit(left,right,path)
    return differences


def run_regression_simulation(test, market, output_dir, reference_dir, mode, chunk_days, *, buffer_count=1, allow_record=False):
    """Reuse preserved CPU output, or compare an actual GPU64 replay to it."""
    from common.comm import ipc
    from gpu_full_market_config import fullMarketRegistry
    from gpu_market_observer import ReusableMarketObserver
    from research.core.cli.simulation_input import validate
    from research.core.simulation.results.result_store import ResultWorker, readResult
    from research.core.simulation.simulation import Simulation
    import torch
    if type(buffer_count) is not int or buffer_count not in (1,2):
        raise ValueError('buffer_count must be 1 or 2')
    if mode not in ('CPU','GPU64') or type(chunk_days) is not int or not 1 <= chunk_days <= 30:
        raise ValueError('mode must be CPU/GPU64 and chunk_days an integer from 1 to 30')
    test.assertEqual((market.start, market.bars, len(market.markets)), (1719792000,43201,10))
    output_dir, reference_dir = _directory(output_dir), _directory(reference_dir)
    if output_dir == reference_dir:
        raise ValueError('Use separate simulation output and CPU reference directories')
    os.environ['ATM_RESEARCH_FULL_OBSERVER'] = 'confirm'
    request = _request(market)
    bundle_path = reference_dir/'simulation_reference.json'
    record = allow_record and mode == 'CPU' and not bundle_path.exists()
    if record and any(reference_dir.iterdir()):
        raise FileExistsError('Incomplete CPU baseline retained; refusing to regenerate it')
    identity = _identity(market, request, reference_dir, record=record)
    bundle = None
    if bundle_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
        if bundle['identity'] != identity:
            raise ValueError('CPU reference conditions, source, archive or fixed weights changed')
        import numpy as np
        analysis_manifest = json.loads((reference_dir/'cpu_reference.json').read_text(encoding='utf-8'))
        recorded_runtime = analysis_manifest.get('identity',{}).get('runtime')
        required_runtime = dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__))
        if recorded_runtime != required_runtime:
            raise ValueError('CPU reference must record matching Python, NumPy and Torch versions; missing values are not permitted')
        for name, digest in bundle['files'].items():
            path = reference_dir/name
            if not path.resolve().is_relative_to(reference_dir) or _hash(path) != digest:
                raise ValueError('CPU reference file failed integrity verification: '+name)
        if mode == 'CPU':
            with (reference_dir/bundle['result_bin']).open('rb') as stream:
                saved_result = readResult(stream)['result']
            reused = dict(bundle['measurement'], trades=_trade_coverage(saved_result),
                reference_reused=True, reference=str(bundle_path))
            _write(output_dir/'measurement.json',reused)
            return _json_value(reused)
    elif not record:
        raise FileNotFoundError('Preserved CPU bundle is required; regression never regenerates it')
    if (output_dir/'measurement.json').exists() or (reference_dir/'cpu_reference.npy').exists() and mode=='CPU':
        raise FileExistsError('Refusing to overwrite an existing or interrupted replay; retain it and choose a fresh directory')
    code = 'regression_'+mode
    settings = dict(deepcopy(request), device='CPU' if mode=='CPU' else 'GPU', simulationCode=code)
    if mode != 'CPU':
        settings.update(enginePrecision=64, analysisPrecision=64, strategyParameterPrecision=64)
    params = validate(settings)
    observer = simulation = measurements = None
    initial_vram = 0
    report = dict(mode=mode, status='running', reference_reused=mode!='CPU', chunk_days=chunk_days,
        symbols=list(market.markets), bars=market.bars, modules=17, seed=0, repeats=1, warmup_runs=0,
        kips_denominator='10 symbols × 43201 observed minutes / wall seconds / 1000',
        instrumented=True, requested_buffer_count=buffer_count,
        unverified=['Independent future-data mutation check is a separate short regression stage',
                    'Buffer diagnostics count submissions; optional event waits are in buffer_timings.json and busy-kernel intersection is restricted to the separate short CUPTI calibration',
                    'Archive record timestamps do not establish exchange publication/receive availability'])
    import platform
    report['environment'] = dict(platform=platform.platform(),python=sys.version,torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,device='CPU' if mode=='CPU' else torch.cuda.get_device_name(),
        gpu_sources_sha256={str(path.relative_to(PROJECT)):_hash(path) for path in sorted(
            (PROJECT/'src/research/core/simulation/gpu').glob('*')) if path.suffix in ('.py','.cu','.cuh')})
    _write(output_dir/'conditions.json', dict(identity=identity, mode=mode, chunk_days=chunk_days,
                                             buffer_count=buffer_count))
    begin = time.perf_counter()
    try:
        with ExitStack() as stack:
            spec = stack.enter_context(fullMarketRegistry())
            observer = ReusableMarketObserver(tuple(market.markets), market.start, market.bars, spec.features,
                reference_dir=reference_dir, mode='record_cpu' if mode=='CPU' else 'compare_gpu')
            stack.callback(observer.close)
            channels = {name:queue.Queue() for name in ('SIMULATOR0','SIMULATIONMANAGER')}
            client, server = ipc.IPCAssistant('SIMULATOR0',channels), ipc.IPCAssistant('SIMULATIONMANAGER',channels)
            stack.callback(client.terminate)
            stack.callback(server.terminate)
            updates = []
            for name in ('onSimulationUpdate','onSimulationCompletion'):
                server.addFARHandler(name,lambda requester, **event: updates.append(event),
                    executionThread=ipc._THREADTYPE_MT,immediateResponse=False)
            worker = ResultWorker(output_dir,server)
            worker.start()
            stack.callback(worker.terminate)
            original_path = worker.store.resultPath(code)
            if original_path.exists():
                raise FileExistsError('Refusing to replace preserved original result '+str(original_path))
            if mode != 'CPU':
                torch.cuda.synchronize()
                initial_vram = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            with _Measurements() as measurements:
                begin = time.perf_counter()
                kwargs = dict(gpuChunkDays=chunk_days) if mode!='CPU' else {}
                simulation = Simulation(str(PROJECT),0,_ArchiveIPC(market,client),creationTime=market.start,**params,**kwargs)
                if mode != 'CPU':
                    simulation.setGPUBufferCount(buffer_count)
                simulation.start()
                (observer.start_cpu if mode=='CPU' else observer.start_gpu)(simulation)
                checkpoint = begin+60
                while simulation.getStatus() not in ('ERROR','COMPLETED'):
                    simulation.ipcA.processFARRs()
                    simulation.process()
                    server.processFARs()
                    if observer.errors:
                        raise AssertionError('Analysis observation failed: '+repr(observer.errors))
                    if time.perf_counter() >= checkpoint:
                        observer.progress()
                        checkpoint = time.perf_counter()+60
                    time.sleep(.0005)
                test.assertEqual(simulation.getStatus(),'COMPLETED',simulation._Simulation__errorMsg)
                notification_deadline = time.perf_counter()+10
                while not any(event.get('simulationCode')==code and 'simulationSummary' in event for event in updates):
                    server.processFARs()
                    if time.perf_counter() > notification_deadline:
                        raise AssertionError('Saved replay completion acknowledgement was not delivered')
                    time.sleep(.0005)
                if mode!='CPU':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                report.update(seconds=elapsed,kips=market.bars*len(market.markets)/elapsed/1000)
            report.update(measurements.result())
            report.update(peak_vram_mib=0 if mode=='CPU' else torch.cuda.max_memory_allocated()/2**20,
                peak_vram_reserved_mib=0 if mode=='CPU' else torch.cuda.max_memory_reserved()/2**20)
            if mode != 'CPU':
                report['buffer_diagnostics'] = simulation.getGPUBufferDiagnostics()
                report.update(initial_vram_mib=initial_vram/2**20,
                    peak_vram_delta_mib=(torch.cuda.max_memory_allocated()-initial_vram)/2**20)
            with original_path.open('rb') as stream:
                record = readResult(stream)
            result = record['result']
            report.update(original_bin=str(original_path), original_bin_sha256=_hash(original_path),
                trades=_trade_coverage(result), ending_balance=result['simulationSummary']['USDT']['walletBalance_final'])
            if mode=='CPU':
                analysis = observer.stop_cpu()
                report.update(status='complete',analysis=analysis,
                    module_measurements={code:dict(calls=measurements.calls['cpu.'+code],
                        host_seconds=measurements.seconds['cpu.'+code],
                        finite_cells=int(observer._cpu_finite[:,indices].sum()),
                        observed_cells=int(observer._checked[:,indices].sum()))
                        for code,indices in observer.groups.items()})
                files = {}
                for path in sorted(worker.store.path_results.glob('*.bin')):
                    destination = reference_dir/path.name
                    with path.open('rb') as source, destination.open('xb') as target:
                        shutil.copyfileobj(source,target)
                    files[destination.name] = _hash(destination)
                files.update({name:_hash(reference_dir/name) for name in ('cpu_reference.npy','cpu_reference.json')})
                report.update(reference_reused=False, reference=str(bundle_path))
                _write(bundle_path,dict(identity=identity,files=files,result_bin=original_path.name,measurement=report))
            else:
                with (reference_dir/bundle['result_bin']).open('rb') as stream:
                    cpu = readResult(stream)['result']
                ignored = {'enginePrecision','analysisPrecision','strategyParameterPrecision'}
                mismatches = _differences({k:v for k,v in cpu.items() if k not in ignored},
                    {k:v for k,v in result.items() if k not in ignored})
                report.update(result_comparison=dict(exact=not mismatches, first_mismatches=mismatches,
                    sample_limit=64, numeric_tolerance=0), cpu_trades=_trade_coverage(cpu))
                expected = (market.bars+chunk_days*1440-1)//(chunk_days*1440)
                report['processed_chunks'] = len(observer.gpu_windows)
                report['module_measurements'] = {code:dict(
                    cache_calls=measurements.calls['gpu.cache.'+code],
                    continuation_calls=measurements.calls['gpu.advance.'+code],
                    observed_cells=int(observer._checked[:,indices].sum()),
                    finite_cells=int(observer._gpu_finite[:,indices].sum()),
                    independent_jobs_per_launch=dict(measurements.module_kernel_jobs[code]),
                    independent_jobs_per_scheduler_call=dict(measurements.grouped_launches[code]),
                    requests=measurements.module_requests[code],
                    independent_jobs_submitted=sum(size*calls for size,calls in measurements.grouped_launches[code].items()),
                    kernel_calls=measurements.module_kernels[code] if code!='NNA' else None,
                    inference_batch_rows=dict(measurements.inference_batches) if code=='NNA' else None,
                    note='NNA model kernels use the Torch backend; counted forward batch rows separately' if code=='NNA' else None)
                    for code,indices in observer.groups.items()}
                try:
                    report['analysis'] = observer.stop_gpu()
                except AssertionError:
                    report['analysis'] = getattr(observer,'report',None) or dict(module_totals={code:dict(checked=int(observer._checked[:,indices].sum()),
                        exact_mismatches=int(observer._exact[:,indices].sum()),outside_tolerance=int(observer._outside[:,indices].sum()))
                        for code,indices in observer.groups.items()},first_failure=observer.first_failure,
                        errors=observer.errors,windows=observer.gpu_windows)
                    raise
                test.assertEqual(len(observer.gpu_windows),expected)
                test.assertEqual(measurements.calls['gpu.evaluate'],expected)
                test.assertFalse(mismatches,'CPU/GPU saved results differ: '+repr(mismatches[:1]))
                report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error))
        if measurements is not None:
            report.update(measurements.result())
        if mode != 'CPU' and simulation is not None:
            report.update(buffer_diagnostics=simulation.getGPUBufferDiagnostics(),
                peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_vram_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        report.setdefault('seconds',time.perf_counter()-begin)
        _write(output_dir/'measurement.json',report)
        raise
    finally:
        if simulation is not None:
            simulation.closeMarketTransport()
    _write(output_dir/'measurement.json',report)
    return _json_value(report)
