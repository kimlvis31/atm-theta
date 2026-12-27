"""Job-boundary observations; never synchronize/reset CUDA or change precision."""
from functools import wraps
import sys
import time

from common import diagnostics


def _device(value):
    value = str(value).lower()
    return 'GPU' if value.startswith(('cuda', 'gpu')) else 'CPU' if value.startswith('cpu') else 'unknown'


def _memory(device, cuda_device=None):
    """Read existing process/allocator counters, without initializing CUDA.

    RSS is a boundary sample. Windows peak_wset is process-lifetime evidence;
    CUDA max_memory_allocated is since the owner's existing reset, not job-only.
    """
    values = {}
    try:
        import psutil
        memory = psutil.Process().memory_info()
        values['rss_sample_bytes'] = int(memory.rss)
        peak = getattr(memory, 'peak_wset', None)
        if peak is None:
            try:
                import resource
                peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)
            except (ImportError, AttributeError, OSError, ValueError):
                pass
        if type(peak) is int:
            values['process_lifetime_rss_peak_bytes'] = peak
    except Exception:
        pass
    if device == 'GPU':
        try:
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                values['cuda_allocator_peak_bytes'] = int(torch.cuda.max_memory_allocated(cuda_device))
                values['cuda_allocated_sample_bytes'] = int(torch.cuda.memory_allocated(cuda_device))
        except Exception:
            pass
    return values


class JobDiagnostics:
    def __init__(self, kind, device='unknown'):
        self.active = diagnostics.enabled()
        self.kind, self.device = kind, _device(device)
        self.cuda_device = device if str(device).lower().startswith('cuda') else None
        self.started = time.perf_counter_ns() if self.active else None
        self.stage_started = self.started
        self.current_stage = 'prepare'
        self.peaks = {}
        self.units = 0
        self.closed = False
        if self.active:
            diagnostics.observe('research_job_started', type=kind, device=self.device)
            self.sample()
            self.started = self.stage_started = time.perf_counter_ns()

    def sample(self):
        if not self.active:
            return
        try:
            for field, value in _memory(self.device, self.cuda_device).items():
                self.peaks[field] = max(self.peaks.get(field, 0), value)
        except Exception:
            pass

    def interval(self, stage, elapsed_ns, units=0):
        if not self.active:
            return
        try:
            elapsed = max(0, elapsed_ns)/1e6
            diagnostics.observe('research_stage_ms', elapsed, type=self.kind, stage=stage, device=self.device,
                                reason='host_elapsed_no_sync' if self.device == 'GPU' else 'monotonic_wall')
            if type(units) is int and units > 0:
                self.units += units
                diagnostics.observe('research_processed_units', units, type=self.kind, stage=stage, device=self.device)
                if elapsed > 0:
                    diagnostics.observe('research_units_per_second', units*1000/elapsed,
                                        type=self.kind, stage=stage, device=self.device,
                                        reason='host_elapsed_no_sync' if self.device == 'GPU' else 'monotonic_wall')
            self.sample()
        except Exception:
            pass

    def transition(self, stage):
        if not self.active or self.closed or stage == self.current_stage:
            return
        now = time.perf_counter_ns()
        self.interval(self.current_stage, now-self.stage_started)
        self.stage_started, self.current_stage = now, stage

    def finish(self, outcome='completed', error=None):
        if not self.active or self.closed:
            return
        self.closed = True
        try:
            now = time.perf_counter_ns()
            self.interval(self.current_stage, now-self.stage_started)
            diagnostics.observe('research_job_ms', (now-self.started)/1e6,
                                type=self.kind, device=self.device, result=outcome)
            diagnostics.observe('research_job_finished', type=self.kind, device=self.device, result=outcome)
            for field, value in self.peaks.items():
                reason = 'boundary_samples' if 'sample' in field else 'process_lifetime' if 'process_lifetime' in field else 'since_existing_allocator_reset'
                diagnostics.observe('research_'+field, value, type=self.kind, device=self.device, reason=reason)
            if 'rss_sample_bytes' not in self.peaks:
                diagnostics.observe('research_memory_unavailable', type=self.kind, reason='rss')
            if 'process_lifetime_rss_peak_bytes' not in self.peaks:
                diagnostics.observe('research_memory_unavailable', type=self.kind, reason='process_rss_peak')
            if self.device == 'GPU' and 'cuda_allocator_peak_bytes' not in self.peaks:
                diagnostics.observe('research_memory_unavailable', type=self.kind, device=self.device, reason='cuda_allocator')
            if outcome == 'failed':
                if error is not None:
                    diagnostics.observe('research_job_error', type=self.kind, device=self.device, reason=type(error).__name__)
                diagnostics.incident('research_job_failure', type=self.kind, device=self.device)
        except Exception:
            pass


def job_stage(kind, *, device_attr=None, units=None):
    """Observe one existing method boundary; preserve its inputs/result/errors."""
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            if not diagnostics.enabled():
                return function(*args, **kwargs)
            device = getattr(args[0], device_attr, 'unknown') if args and device_attr else 'unknown'
            if device == 'unknown' and len(args) > 1:
                device = getattr(args[1], 'device', 'unknown')
            observation = JobDiagnostics(kind, device)
            count = 0
            if units == 'batch_rows' and len(args) > 1:
                try:
                    count = int(args[1].shape[0])
                except Exception:
                    pass
            try:
                result = function(*args, **kwargs)
            except BaseException as error:
                cancelled = type(error).__name__ in ('OptimizationCancelled', 'KeyboardInterrupt', 'GeneratorExit')
                observation.finish('cancelled' if cancelled else 'failed', error)
                raise
            if units == 'evaluations':
                value = getattr(result, 'evaluations', None)
                if type(value) is int:
                    count = value
            if count and observation.active:
                observation.interval('execute', time.perf_counter_ns()-observation.started, count)
            observation.finish()
            return result
        return measured
    return decorate
