"""Best-effort resource sampling. Unsupported sensors remain absent, never zero."""
from collections import deque
import os
import math
from pathlib import Path
import shutil
import subprocess
import time


class ResourceSampler:
    def __init__(self, root, settings):
        self.root = Path(root)
        self.settings = settings
        self.registry = {}
        self.processes = {}
        self.history = {}
        self.previous = {}
        self.peaks = {}
        self.detailTimes = {}
        self.gpuTool = shutil.which('nvidia-smi')
        try:
            import psutil
            self.psutil = psutil
            psutil.cpu_percent(None)
        except ImportError:
            self.psutil = None
        self.register({'pid': os.getpid(), 'process': 'DIAGNOSTICS', 'instance': 'collector'})

    def register(self, packet):
        pid = packet.get('pid')
        if type(pid) is not int or pid <= 0:
            return
        if pid not in self.registry and len(self.registry) >= 256:
            retired = next((key for key, value in self.registry.items() if value['final']), None)
            if retired is None:
                return
            self.registry.pop(retired, None)
            self.processes.pop(retired, None)
            self.history.pop(retired, None)
            self.previous.pop(('process', retired), None)
            self.peaks.pop(retired, None)
            self.detailTimes.pop(retired, None)
        if pid in self.registry and self.registry[pid]['instance'] != packet.get('instance'):
            self.processes.pop(pid, None)
            self.history.pop(pid, None)
            self.previous.pop(('process', pid), None)
            self.peaks.pop(pid, None)
            self.detailTimes.pop(pid, None)
        self.registry[pid] = {'process': packet.get('process', 'WORKER'),
                              'instance': packet.get('instance'), 'lastReceived': time.time(),
                              'lastMonotonic': time.monotonic(),
                              'final': bool(packet.get('final'))}

    def _rates(self, key, counters, now):
        previous = self.previous.get(key)
        self.previous[key] = (now, counters)
        if previous is None or now <= previous[0]:
            return {}
        return {name + '_s': (value - previous[1][name]) / (now - previous[0])
                for name, value in counters.items() if name in previous[1] and value >= previous[1][name]}

    def sample(self):
        self.register({'pid': os.getpid(), 'process': 'DIAGNOSTICS', 'instance': 'collector'})
        now = time.monotonic()
        result = {'kind': 'resource', 'utc': time.time(), 'processes': [], 'system': {},
                  'gpus': [], 'coverage': [],
                  'semantics': {'processCPU': 'percent of one logical CPU; may exceed 100',
                                'privateBytes': 'Windows private commit or USS on other platforms',
                                'io': 'cumulative bytes and monotonic interval rates',
                                'network': 'host totals; not attributed to application',
                                'health': 'OS status and producer heartbeat; not proof of useful work'}}
        result['coverage'].append({'metric': 'process_network_io', 'status': 'unsupported',
                                    'reason': 'portable_per_process_counter_unavailable'})
        if self.psutil is None:
            result['coverage'].append({'metric': 'cpu_memory_io_process', 'status': 'unsupported', 'reason': 'psutil_missing'})
        else:
            psutil = self.psutil
            system = result['system']
            try:
                memory = psutil.virtual_memory()
                system.update({'cpuPercent': psutil.cpu_percent(None), 'ramTotalBytes': memory.total,
                               'ramAvailableBytes': memory.available, 'ramUsedBytes': memory.used,
                               'diskFreeBytes': shutil.disk_usage(self.root).free})
                cpuTimes = psutil.cpu_times()
                system['cpuTimes_s'] = {name: getattr(cpuTimes, name) for name in ('user', 'system', 'idle')
                                        if hasattr(cpuTimes, name)}
                sensors = getattr(psutil, 'sensors_temperatures', None)
                if sensors is not None:
                    try:
                        temperatures = sensors()
                        system['temperatures'] = [{'chip': str(chip)[:64], 'temperatureC': sensor.current}
                                                  for chip, rows in list(temperatures.items())[:8]
                                                  for sensor in rows[:8] if type(sensor.current) in (int, float)
                                                  and math.isfinite(sensor.current)]
                        if not system['temperatures']:
                            result['coverage'].append({'metric': 'cpu_temperature', 'status': 'unsupported'})
                    except (OSError, AttributeError):
                        result['coverage'].append({'metric': 'cpu_temperature', 'status': 'unsupported'})
                else:
                    result['coverage'].append({'metric': 'cpu_temperature', 'status': 'unsupported'})
                disk, network = psutil.disk_io_counters(), psutil.net_io_counters()
                for prefix, source, fields in (('disk', disk, ('read_bytes', 'write_bytes')),
                                                ('network', network, ('bytes_sent', 'bytes_recv'))):
                    if source is None:
                        result['coverage'].append({'metric': prefix, 'status': 'unsupported'})
                        continue
                    counters = {prefix + '_' + name: getattr(source, name) for name in fields}
                    system.update(counters)
                    system.update(self._rates(prefix, counters, now))
            except Exception as error:
                result['coverage'].append({'metric': 'system', 'status': 'unavailable', 'reason': type(error).__name__})
            for pid, metadata in list(self.registry.items()):
                item = {'pid': pid, 'process': metadata['process'], 'lastReceived': metadata['lastReceived'],
                        'instance': metadata['instance'],
                        'heartbeatAge_s': max(0, now - metadata['lastMonotonic']),
                        'producerFinal': metadata['final']}
                try:
                    process = self.processes.get(pid)
                    if process is None:
                        process = self.processes[pid] = psutil.Process(pid)
                        process.cpu_percent(None)
                        item['cpuWarmup'] = True
                    with process.oneshot():
                        memory, cpu = process.memory_info(), process.cpu_times()
                        item.update({'status': process.status(), 'alive': process.is_running(),
                                     'cpuPercent': process.cpu_percent(None), 'cpuUser_s': cpu.user,
                                     'cpuSystem_s': cpu.system, 'rssBytes': memory.rss,
                                     'threads': process.num_threads()})
                        private = getattr(memory, 'private', None)
                        fullMemory = None
                        if private is None:
                            try:
                                fullMemory = process.memory_full_info()
                                private = getattr(fullMemory, 'uss', None)
                            except (AttributeError, OSError, psutil.Error):
                                pass
                        if private is not None:
                            item['privateBytes'] = private
                        else:
                            result['coverage'].append({'metric': 'privateBytes', 'pid': pid, 'status': 'unsupported'})
                        try:
                            io = process.io_counters()
                            counters = {'readBytes': io.read_bytes, 'writeBytes': io.write_bytes}
                            item.update(counters)
                            item.update(self._rates(('process', pid), counters, now))
                        except (AttributeError, OSError, psutil.Error):
                            result['coverage'].append({'metric': 'processIO', 'pid': pid, 'status': 'unsupported'})
                    history = self.history.setdefault(pid, deque(maxlen = 120))
                    history.append((now, item['rssBytes'], item['threads']))
                    self._memoryTrend(process, item, now, result, fullMemory)
                    if len(history) > 1 and now > history[0][0]:
                        item['rssGrowthBytes_h'] = (item['rssBytes'] - history[0][1]) * 3600 / (now - history[0][0])
                        item['threadChange'] = item['threads'] - history[0][2]
                    if item['heartbeatAge_s'] > self.settings['summaryInterval_s'] * 3 and not metadata['final']:
                        item['health'] = 'heartbeat_stale'
                    else:
                        item['health'] = 'finished' if metadata['final'] else 'observed'
                except Exception as error:
                    item.update({'alive': False, 'health': 'exited' if metadata['final'] else 'unavailable',
                                 'reason': type(error).__name__})
                    self.processes.pop(pid, None)
                result['processes'].append(item)
        self._gpu(result)
        return result

    def _memoryTrend(self, process, item, now, result, fullMemory = None):
        pid = item['pid']
        history = self.history[pid]
        peaks = self.peaks.setdefault(pid, {})
        for field in ('rssBytes', 'privateBytes'):
            if field in item:
                peaks[field] = max(peaks.get(field, 0), item[field])
        item['peakRssBytes'] = peaks.get('rssBytes')
        if 'privateBytes' in peaks:
            item['peakPrivateBytes'] = peaks['privateBytes']
        item['trendWindow_s'] = max(0, now - history[0][0])
        recent = list(history)[-5:]
        sustained = (len(recent) >= 5 and
                     all(right[1] >= left[1] for left, right in zip(recent, recent[1:])) and
                     recent[-1][1] - recent[0][1] >= max(16 * 1024 ** 2, recent[0][1] * .02))
        item['memoryGrowth'] = ('sustained_growth' if sustained else
                                'insufficient_samples' if len(recent) < 5 else 'no_sustained_growth')
        item['memoryGrowthCause'] = 'unconfirmed'
        if not self.settings.get('memoryDetails', False):
            item['memoryDetailStatus'] = 'disabled'
            return
        if not sustained:
            item['memoryDetailStatus'] = 'not_triggered'
            return
        if now - self.detailTimes.get(pid, -float('inf')) < self.settings['memoryDetailInterval_s']:
            item['memoryDetailStatus'] = 'rate_limited'
            return
        self.detailTimes[pid] = now
        try:
            detail = process.memory_full_info() if fullMemory is None else fullMemory
            # Numeric fields only; paths, mapped-file names, and object contents are never queried.
            item['memoryDetails'] = {name: getattr(detail, name) for name in ('uss', 'pss', 'swap', 'private', 'data')
                                     if type(getattr(detail, name, None)) in (int, float)}
            item['memoryDetailStatus'] = 'available' if item['memoryDetails'] else 'unsupported'
        except Exception as error:
            item['memoryDetailStatus'] = 'unavailable'
            result['coverage'].append({'metric': 'memoryDetails', 'pid': pid,
                                        'status': 'unavailable', 'reason': type(error).__name__})

    def _gpu(self, result):
        if self.gpuTool is None:
            result['coverage'].append({'metric': 'gpu', 'status': 'unsupported', 'reason': 'nvidia_smi_missing'})
            return
        names = ('index', 'utilization.gpu', 'memory.used', 'memory.total', 'temperature.gpu', 'power.draw')
        fields = ('index', 'utilizationPercent', 'vramUsedMiB', 'vramTotalMiB', 'temperatureC', 'powerW')
        try:
            response = subprocess.run([self.gpuTool, '--query-gpu=' + ','.join(names),
                                       '--format=csv,noheader,nounits'], capture_output = True,
                                      text = True, timeout = 1, check = False,
                                      creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if response.returncode:
                result['coverage'].append({'metric': 'gpu', 'status': 'unavailable', 'reason': 'query_failed'})
                return
            for row in response.stdout[:16384].splitlines()[:32]:
                values = row.split(',')
                if len(values) != len(fields):
                    continue
                gpu = {}
                for name, raw in zip(fields, values):
                    try:
                        value = float(raw.strip())
                        if value >= 0 and value < float('inf'):
                            gpu[name] = value
                    except ValueError:
                        result['coverage'].append({'metric': 'gpu.' + name, 'status': 'unsupported'})
                result['gpus'].append(gpu)
        except (OSError, subprocess.TimeoutExpired) as error:
            result['coverage'].append({'metric': 'gpu', 'status': 'unavailable', 'reason': type(error).__name__})
