"""External host/GPU samples. Join db_stages process counters by launch and epoch."""
import json
import os
from pathlib import Path
import subprocess
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / 'logs/live/core/collection50_20261214_2321'
INTERVAL = 5.0
LOG_LIMIT = 20_000_000_000


def emit(event, **fields):
    print(json.dumps(dict(event = event, **fields), allow_nan = False, separators = (',', ':')), flush = True)


def logSize():
    total = 0
    for directory, _, files in os.walk(ROOT / 'logs', followlinks = False):
        for name in files:
            try:
                total += os.stat(os.path.join(directory, name), follow_symlinks = False).st_size
            except FileNotFoundError:
                continue
    return total


def gpuSample():
    fields = ('utilization.gpu', 'utilization.memory', 'memory.used', 'memory.total')
    result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=' + ','.join(fields),
                             '--format=csv,noheader,nounits'], capture_output = True, text = True,
                            check = True, timeout = 3, creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    utilization, memoryBusy, used, total = map(int, result.stdout.strip().split(','))
    return dict(gpu_pct = utilization, memory_busy_pct = memoryBusy,
                vram_used_bytes = used * 1048576, vram_total_bytes = total * 1048576)


class LivePaperPerformance(unittest.TestCase):
    def test_follow_launch(self):
        if os.environ.get('ATM_PAPER_PERF') != 'follow':
            self.skipTest('Explicit ATM_PAPER_PERF=follow required')
        import psutil
        number = int(os.environ['ATM_PAPER_LAUNCH'])
        launch = json.loads((DIRECTORY / f'launch_{number:02d}.json').read_text(encoding = 'utf-8-sig'))
        process = psutil.Process(launch['main'])
        self.assertLess(abs(process.create_time() - launch['created']), 0.1)
        self.assertTrue(any((Path(process.cwd()) / arg).resolve() == ROOT / 'src/live/core/main.py'
                            for arg in process.cmdline()[1:] if arg.endswith('main.py')))
        psutil.cpu_percent()
        emit('performance_start', epoch = time.time(), launch = number, pid = process.pid,
             created = launch['created'], revision = launch['revision'], logical_cpus = psutil.cpu_count(),
             interval_s = INTERVAL, scope = 'host and GPU 0, not per-process', log_limit_bytes = LOG_LIMIT)
        due = time.monotonic()
        count = 0
        while process.is_running():
            started, epoch = time.monotonic(), time.time()
            memory = psutil.virtual_memory()
            values = dict(cpu_pct = psutil.cpu_percent() if count else None,
                          ram_available_bytes = memory.available, ram_total_bytes = memory.total)
            try:
                values.update(gpuSample())
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                values['gpu_error'] = type(error).__name__
            if count % 60 == 0:
                size = logSize()
                values.update(log_bytes = size, retention_due = size >= LOG_LIMIT * 0.85)
                if size >= LOG_LIMIT * 0.975:
                    emit('performance_budget_stop', epoch = epoch, **values)
                    break
            elapsed = time.monotonic() - started
            emit('host_sample', epoch = epoch, seq = count, late_ms = round(1000 * (started - due), 2),
                 sample_ms = round(1000 * elapsed, 2), **values)
            count += 1
            due += INTERVAL
            if due < time.monotonic():
                due = time.monotonic() + INTERVAL
            time.sleep(max(0, due - time.monotonic()))
        emit('performance_end', epoch = time.time(), samples = count)
