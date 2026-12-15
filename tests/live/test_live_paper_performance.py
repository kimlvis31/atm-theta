"""External host/GPU samples. Join db_stages process counters by launch and epoch."""
import json
import math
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


def readTemperatures(output):
    values = {}
    for name, token in zip(('gpu_c', 'vram_c'), output.strip().split(','), strict = True):
        try:
            value = float(token)
        except ValueError:
            value = None
        values[name] = value if value is not None and math.isfinite(value) else None
    return values


class LivePaperPerformance(unittest.TestCase):
    def test_temperature_fields(self):
        self.assertEqual(readTemperatures('46.53, N/A'), {'gpu_c': 46.53, 'vram_c': None})
        self.assertEqual(readTemperatures('NaN, 68'), {'gpu_c': None, 'vram_c': 68.0})

    def test_follow_launch(self):
        mode = os.environ.get('ATM_PAPER_PERF')
        if mode not in ('follow', 'temperature'):
            self.skipTest('Explicit ATM_PAPER_PERF=follow or temperature required')
        import psutil
        number = int(os.environ['ATM_PAPER_LAUNCH'])
        launch = json.loads((DIRECTORY / f'launch_{number:02d}.json').read_text(encoding = 'utf-8-sig'))
        process = psutil.Process(launch['main'])
        self.assertLess(abs(process.create_time() - launch['created']), 0.1)
        self.assertTrue(any((Path(process.cwd()) / arg).resolve() == ROOT / 'src/live/core/main.py'
                            for arg in process.cmdline()[1:] if arg.endswith('main.py')))
        psutil.cpu_percent()
        if mode == 'temperature':
            self.followTemperatures(process, launch, number)
            return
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

    def followTemperatures(self, process, launch, number):
        # The ACPI thermal zone is not identified as a CPU or DIMM sensor.
        emit('temperature_start', epoch = time.time(), launch = number, pid = process.pid,
             created = launch['created'], interval_s = INTERVAL, source = 'nvidia-smi GPU 0',
             unavailable = ['cpu_c', 'ram_c'], unsupported_readings = None)
        count = 0
        due = time.monotonic()
        while process.is_running():
            started, epoch = time.monotonic(), time.time()
            if count % 60 == 0 and logSize() >= LOG_LIMIT * 0.975:
                emit('temperature_budget_stop', epoch = epoch)
                break
            values = dict(cpu_c = None, ram_c = None, gpu_c = None, vram_c = None)
            try:
                result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=temperature.gpu,temperature.memory',
                                         '--format=csv,noheader,nounits'], capture_output = True, text = True,
                                        check = True, timeout = 3, creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                values.update(readTemperatures(result.stdout))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                values['error_type'] = type(error).__name__
            emit('temperature_sample', epoch = epoch, seq = count,
                 sample_ms = round((time.monotonic() - started) * 1000, 2), **values)
            count += 1
            due = max(due + INTERVAL, time.monotonic())
            time.sleep(max(0, due - time.monotonic()))
        emit('temperature_end', epoch = time.time(), samples = count)
