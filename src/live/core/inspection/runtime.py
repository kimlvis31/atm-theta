"""Best-effort host and Live process observations, separate from collection rates."""

import math
import shutil
import subprocess
import time
from pathlib import Path


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _isLive(process, root):
    """Match this checkout's entry point without exposing process command lines."""
    arguments = process.cmdline()
    if not arguments or not Path(arguments[0]).name.lower().startswith(('python', 'pypy')) or '-c' in arguments[1:]:
        return False
    directory = Path(process.cwd()).resolve()
    if any(arguments[index:index + 2] == ['-m', 'live.core.main'] for index in range(len(arguments))):
        return directory == root or root in directory.parents
    target = root / 'src' / 'live' / 'core' / 'main.py'
    for argument in arguments[1:]:
        if argument.startswith('-'):
            continue
        candidate = Path(argument)
        if not candidate.is_absolute():
            candidate = directory / candidate
        if candidate.resolve() == target:
            return True
    return False


def _gpuSnapshot():
    executable = shutil.which('nvidia-smi')
    if executable is None:
        return {'status': 'unavailable', 'devices': []}
    try:
        result = subprocess.run(
            [executable, '--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True,
            **({'creationflags': subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, 'CREATE_NO_WINDOW') else {}))
        devices = []
        for line in result.stdout.splitlines():
            values = line.split(',')
            if len(values) != 5:
                continue
            row = {}
            for name, value in zip(('index', 'utilizationPercent', 'memoryUsedMiB', 'memoryTotalMiB', 'temperatureC'), values):
                try:
                    row[name] = _number(float(value.strip()))
                except ValueError:
                    row[name] = None
            devices.append(row)
        return {'status': 'ok' if devices else 'unavailable', 'devices': devices}
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {'status': 'unavailable', 'devices': []}


def inspectRuntime(root):
    """Return JSON-safe current observations; missing sensors are unknown, never zero."""
    root = Path(root).resolve()
    report = {'observedAt': time.time(), 'kind': 'runtime_snapshot', 'status': 'unavailable',
              'system': {}, 'live': {'processCount': 0, 'rssBytes': None, 'privateBytes': None,
                                    'cpuSeconds': None, 'cpuPercent': None},
              'temperatures': [], 'gpu': _gpuSnapshot()}
    try:
        import psutil
    except ImportError:
        return report
    errors = (psutil.Error, OSError, ValueError)
    try:
        memory = psutil.virtual_memory()
        report['system'] = {'cpuPercent': _number(psutil.cpu_percent(interval=0.1)),
                            'memoryTotalBytes': memory.total, 'memoryUsedBytes': memory.used,
                            'memoryAvailableBytes': memory.available, 'memoryPercent': memory.percent}
    except errors:
        pass
    processes = {}
    mainProcesses = []
    denied = False
    for process in psutil.process_iter():
        try:
            if _isLive(process, root):
                processes[process.pid] = process
                mainProcesses.append({'pid': process.pid, 'startedAt': process.create_time()})
                for child in process.children(recursive=True):
                    processes[child.pid] = child
        except psutil.AccessDenied:
            denied = True
        except errors:
            continue
    rss, private, cpu, readable, privateComplete = 0, 0, 0.0, 0, True
    identities = []
    for process in processes.values():
        try:
            memory = process.memory_info()
            times = process.cpu_times()
            identity = {'pid': process.pid, 'startedAt': process.create_time()}
            rss += memory.rss
            cpu += times.user + times.system
            identities.append(identity)
            readable += 1
            value = getattr(memory, 'private', None)
            if value is None:
                try:
                    value = getattr(process.memory_full_info(), 'uss', None)
                except errors:
                    value = None
            if value is None:
                privateComplete = False
            else:
                private += value
        except errors:
            privateComplete = False
    report['live'].update(processCount=len(processes), observedProcessCount=readable,
                          mainProcessCount=len(mainProcesses), mainProcesses=mainProcesses,
                          processIdentities=sorted(identities, key=lambda row: row['pid']),
                          status=('observed' if readable == len(processes) else 'partial') if readable else ('unavailable' if denied else 'not_found'),
                          rssBytes=rss if readable and readable == len(processes) else None,
                          observedRssBytes=rss if readable else None,
                          privateBytes=private if readable and privateComplete and readable == len(processes) else None,
                          cpuSeconds=cpu if readable else None,
                          privateMemoryKind='private_bytes_or_uss',
                          cpuPercentReason='requires_comparable_process_interval')
    try:
        sensors = psutil.sensors_temperatures() if hasattr(psutil, 'sensors_temperatures') else {}
        for chip, entries in sensors.items():
            for entry in entries:
                current = _number(entry.current)
                if current is not None:
                    report['temperatures'].append({'chip': chip, 'label': entry.label or chip,
                                                   'temperatureC': current})
    except errors:
        pass
    report['status'] = 'ok' if report['system'] else 'partial'
    return report
