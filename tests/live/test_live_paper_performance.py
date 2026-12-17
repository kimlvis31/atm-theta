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
        if mode not in ('follow', 'temperature', 'tm_threads'):
            self.skipTest('Explicit ATM_PAPER_PERF=follow, temperature or tm_threads required')
        import psutil
        number = int(os.environ['ATM_PAPER_LAUNCH'])
        if mode == 'tm_threads':
            self.assertGreater(number, 0)
        launch = json.loads((DIRECTORY / f'launch_{number:02d}.json').read_text(encoding = 'utf-8-sig'))
        process = psutil.Process(launch['main'])
        if mode == 'tm_threads':
            self.followTmThreads(process, launch, number)
            return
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

    def followTmThreads(self, process, launch, number):
        import psutil
        seconds = float(os.environ['ATM_PAPER_TM_SECONDS'])
        self.assertTrue(math.isfinite(seconds) and 1 <= seconds <= 3600)
        tmPid = int(os.environ['ATM_PAPER_TM_PID'])
        self.assertGreater(tmPid, 0)
        tmCreated = float(os.environ['ATM_PAPER_TM_CREATED'])
        self.assertTrue(math.isfinite(tmCreated))
        tm = psutil.Process(tmPid)
        interval = 0.05
        outputLimit = 64 * 1024 * 1024
        outputBytes = 0
        count = 0
        missedSlots = 0
        previousEpoch = None
        previousOrdinal = None
        parentCheckedMinute = None
        reason = 'duration'

        def identityMatches(checkParent = False):
            return (process.is_running() and tm.is_running()
                    and abs(process.create_time() - launch['created']) < 0.001
                    and abs(tm.create_time() - tmCreated) < 0.001
                    and (not checkParent or tm.ppid() == process.pid))

        def record(event, **fields):
            nonlocal outputBytes
            line = json.dumps(dict(event = event, **fields), allow_nan = False, separators = (',', ':'))
            size = len(line.encode('utf-8')) + 1
            if outputBytes + size > outputLimit - 4096:
                return False
            print(line, flush = True)
            outputBytes += size
            return True

        def slotOrdinal(epoch):
            minute = math.floor(epoch / 60)
            slot = math.floor((epoch - minute * 60 - 1 + 0.000001) / interval) + 1
            return minute * 160 + min(160, max(0, slot))

        self.assertTrue(identityMatches(checkParent = True), 'MAIN/TM identity or direct parent mismatch')
        initialLogBytes = logSize()
        started = time.monotonic()
        deadline = started + seconds
        record('tm_threads_start', epoch = time.time(), launch = number,
               main_pid = process.pid, main_created = launch['created'],
               tm_pid = tm.pid, tm_created = tmCreated, duration_s = seconds,
               interval_s = interval, window_seconds = [1, 9], window_end_exclusive = True,
               first_sample_immediate = True, output_limit_bytes = outputLimit,
               log_limit_bytes = LOG_LIMIT, log_bytes = initialLogBytes,
               scope = 'external CPU counters; thread roles unknown')
        due = time.time()
        nextBudgetCheck = started + 60
        try:
            while time.monotonic() < deadline:
                if initialLogBytes >= LOG_LIMIT * 0.975:
                    reason = 'log_budget'
                    break
                now = time.monotonic()
                if now >= nextBudgetCheck:
                    size = logSize()
                    nextBudgetCheck = time.monotonic() + 60
                    if size >= LOG_LIMIT * 0.975:
                        reason = 'log_budget'
                        break
                epoch = time.time()
                if epoch < due:
                    time.sleep(min(1, due - epoch, max(0, deadline - time.monotonic())))
                    continue
                minute = math.floor(epoch / 60) * 60
                if count and not minute + 1 <= epoch < minute + 9:
                    due = minute + (1 if epoch < minute + 1 else 61)
                    continue
                sampleStarted, epochStart = time.monotonic(), time.time()
                if not identityMatches(checkParent = minute != parentCheckedMinute):
                    reason = 'identity_changed'
                    break
                parentCheckedMinute = minute
                threads = tm.threads()
                cpu = tm.cpu_times()
                if not identityMatches():
                    reason = 'identity_changed_during_sample'
                    break
                epochEnd = time.time()
                sampleMs = (time.monotonic() - sampleStarted) * 1000
                ordinal = slotOrdinal(epochStart)
                missed = max(0, ordinal - previousOrdinal - 1) if previousOrdinal is not None else None
                missedSlots += missed or 0
                windowSlot = (math.floor((epochStart - minute - 1 + 0.000001) / interval)
                              if minute + 1 <= epochStart < minute + 9 else None)
                if not record('tm_threads_sample', seq = count, epoch_start = epochStart,
                              epoch_end = epochEnd, scheduled_epoch = due,
                              previous_start_gap_s = None if previousEpoch is None else epochStart - previousEpoch,
                              late_ms = (epochStart - due) * 1000, missed_slots_since_previous = missed,
                              window_minute_epoch = minute, window_slot = windowSlot,
                              sample_ms = sampleMs, process_user_s = cpu.user, process_system_s = cpu.system,
                              threads = [dict(tid = thread.id, user_s = thread.user_time,
                                              system_s = thread.system_time) for thread in threads]):
                    reason = 'output_budget'
                    break
                count += 1
                previousEpoch = epochStart
                previousOrdinal = ordinal
                # Advance on the wall-clock grid without replaying missed samples.
                epoch = time.time()
                minute = math.floor(epoch / 60) * 60
                if epoch < minute + 1:
                    due = minute + 1
                elif epoch < minute + 9:
                    due = minute + 1 + (math.floor((epoch - minute - 1) / interval) + 1) * interval
                else:
                    due = minute + 61
        except (psutil.NoSuchProcess, psutil.AccessDenied) as error:
            reason = type(error).__name__
        finally:
            emit('tm_threads_end', epoch = time.time(), samples = count,
                 missed_slots_between_samples = missedSlots,
                 elapsed_s = time.monotonic() - started, reason = reason,
                 sample_output_bytes = outputBytes, output_limit_bytes = outputLimit)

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
