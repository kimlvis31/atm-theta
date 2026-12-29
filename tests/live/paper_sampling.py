"""Sanitized, bounded Linux observations for the existing guarded paper monitor.

This module never queries IPC, starts a core, or performs account operations.
Resource collection happens after the monitor releases its GUI listener.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


INTERVAL = 30
MAX_LINE = 128 * 1024
MAX_DAY = 512 * 1024 * 1024
MAX_LOGS = 20_000_000_000
ACCOUNT_IDS = tuple('ATM_PAPER_%02d' % value for value in range(1, 5))
OBSERVATIONS = ('requests', 'acknowledged', 'post_only_rejected', 'fill_events',
                'round_trips', 'clear_requests', 'open_positions', 'pending_orders',
                'response_latency_count', 'response_latency_total_ms', 'response_latency_max_ms')
RISK = ('risk_halted', 'uncertain', 'snapshot_known', 'restart_requires_manual_resume')
STRATEGIES = ('MMACDDEFAULT', 'SPDDEFAULT', 'example_momentum')
TIMING = ('apiToAnalyzer_ms', 'analyzerStreamHandling_ms',
          'arrivalToGenerationStart_ms', 'arrivalToTradeManager_ms')


def inspection_enabled(mode, environment=None):
    environment = os.environ if environment is None else environment
    if 'ATM_PAPER_INSPECTION' not in environment:
        return False
    if (environment.get('ATM_PAPER_INSPECTION') != 'confirm' or mode != 'monitor'
            or environment.get('ATM_PAPER') != 'confirm'
            or environment.get('ATM_PAPER_MONITOR_MEASUREMENT') != 'confirm'
            or environment.get('ATM_PAPER_ALLOW_MIXED_READ_ONLY') != 'confirm'
            or environment.get('ATM_MULTI_EXTRA_RKLB') != 'confirm'
            or environment.get('ATM_MEASUREMENT_PAPER') == 'confirm'
            or not sys.platform.startswith('linux')):
        raise ValueError('Inspection requires the confirmed Linux combined read-only paper monitor')
    if environment.get('ATM_PAPER_MONITOR_INTERVAL', '30') != '30':
        raise ValueError('Inspection sample interval must be 30 seconds')
    return True


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def boolean(value):
    return value if type(value) is bool else None


def identifier(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_. -]{1,64}', value) else None


def _status(value):
    if type(value) is int and 0 <= value <= 7:
        return value
    return value if value in ('ACTIVE', 'INACTIVE', 'RUNNING', 'STOPPED', 'INITIALIZING',
                             'READY', 'ERROR', 'ANALYZING', 'CURRENCYNOTFOUND', 'WAITINGTRADING',
                             'CONFIGNOTFOUND', 'WAITINGSTREAM', 'WAITINGDATAAVAILABLE', 'QUEUED',
                             'FETCHING', 'INITIALANALYZING',
                             'current', 'stale', 'missing', 'future', 'unknown', 'empty') else None


def analysis_sample(row, symbols):
    if not isinstance(row, dict) or row.get('symbol') not in symbols:
        return None
    symbol = row['symbol']
    if row.get('code') not in ('PAPER_' + symbol, 'MEASUREMENT_RKLB_ANALYSIS'):
        return None
    result = {'code': row['code'], 'symbol': symbol, 'status': _status(row.get('status')),
              'chronologicalStatus': _status(row.get('chronologicalStatus')),
              'analyzer': row.get('analyzer') if isinstance(row.get('analyzer'), str) and
                  re.fullmatch(r'ANALYZER[0-9]{1,3}', row['analyzer']) else None,
              'nnaReady': boolean(row.get('nnaReady')),
              'nnaCount': len(row['nna']) if isinstance(row.get('nna'), list) else None,
              'nnaValueReadyCount': sum(isinstance(item, dict) and number(item.get('value')) is not None
                  for item in row['nna']) if isinstance(row.get('nna'), list) else None}
    for key in ('lastReceived', 'latestOutputTimestamp', 'paperReceived_ns', 'paperPrevReceived_ns',
                'generalIndicatorCount', 'generalIndicatorsReady', 'barCloseToReceive_ms',
                'averageAnalysisGenerationTime_ns'):
        result[key] = number(row.get(key))
    earlier = row.get('paperEarlierReceived_ns')
    result['paperEarlierReceived_ns'] = [number(value) for value in earlier[:3]] if isinstance(earlier, (list, tuple)) else None
    missing = row.get('missingGeneralIndicators')
    # Indicator codes contain configuration identifiers only; never copy arbitrary objects.
    result['missingGeneralIndicatorCount'] = len(missing) if isinstance(missing, list) else None
    result['missingGeneralIndicators'] = ([item for item in missing[:64]
        if isinstance(item, str) and re.fullmatch(r'[012]_(MMACD|SWING_0|SMA_0|EMA_0|WMA_0|BOL_0|DMIxADX_0|MFI_0|PSAR_0|VOL_0|NES_0|WOI_0|MST_0)', item)] if isinstance(missing, list) else None)
    ready = row.get('strategyInputsReady')
    result['strategyInputsReady'] = ({key: boolean(ready.get(key)) for key in STRATEGIES}
                                     if isinstance(ready, dict) else None)
    timing = row.get('paperTiming')
    result['paperTiming'] = None
    if isinstance(timing, dict):
        result['paperTiming'] = {key: number(timing.get(key)) for key in
                                ('openTime', 'generation_ms', 'dispatchToTradeManager_ms', 'sampleIntervalMinutes')}
        types = timing.get('dataTypes', {})
        result['paperTiming']['dataTypes'] = {
            label: {key: number(types.get(label, {}).get(key)) for key in TIMING}
            for label in ('K', 'D', 'A', 'M') if isinstance(types, dict) and isinstance(types.get(label), dict)}
    return result


def account_sample(row, name, symbols, measurement=None):
    row = row if isinstance(row, dict) else {}
    positions = row.get('positions')
    positions = {key: value for key, value in positions.items() if key in symbols and isinstance(value, dict)} if isinstance(positions, dict) else None
    guard = measurement if isinstance(measurement, dict) else {}
    counts = {'nEnabledPositions': None, 'nOpenPositions': None, 'nPendingHandlers': None,
              'nPendingRequests': None, 'pendingSymbols': None}
    if positions is not None:
        counts.update(nEnabledPositions=sum(p.get('tradeStatus') is True for p in positions.values())
                          if all(type(p.get('tradeStatus')) is bool for p in positions.values()) else None,
                      nOpenPositions=sum(number(p.get('quantity')) != 0 for p in positions.values())
                          if all(number(p.get('quantity')) is not None for p in positions.values()) else None,
                      nPendingHandlers=sum(max(0, p['pendingHandlers']) for p in positions.values())
                          if all(number(p.get('pendingHandlers')) is not None for p in positions.values()) else None,
                      nPendingRequests=sum(p.get('orderRequestPending') is True for p in positions.values())
                          if all(type(p.get('orderRequestPending')) is bool for p in positions.values()) else None,
                      pendingSymbols=sorted(s for s, p in positions.items()
                          if p.get('orderRequestPending') is True or (number(p.get('pendingHandlers')) or 0) > 0))
    return {'id': name, 'exists': boolean(row.get('exists')) if name == ACCOUNT_IDS[3] else bool(row) or None,
            'status': _status(row.get('status')), 'enabled': boolean(row.get('tradeStatus')),
            'armed': boolean(guard.get('armed')), 'risk': {key: boolean(guard.get(key)) for key in RISK}, **counts}


class Resources:
    def __init__(self):
        self.previous = {}
        self.host_primed = False

    def sample(self, client):
        psutil = client.psutil
        result = {'host': {}, 'gpu': {'status': 'unavailable', 'devices': []},
                  'temperatures': {'status': 'unavailable', 'readings': []},
                  'processes': [], 'processErrors': 0, 'processLimitReached': False}
        try:
            memory = psutil.virtual_memory()
            cpu = number(psutil.cpu_percent(interval=None))
            result['host'] = {'cpuPercent': cpu if self.host_primed else None,
                              'ramTotalBytes': number(memory.total), 'ramUsedBytes': number(memory.used),
                              'ramPercent': number(memory.percent)}
            self.host_primed = True
        except (OSError, AttributeError, psutil.Error):
            result['host'] = {'status': 'unavailable'}
        try:
            readings = psutil.sensors_temperatures()
            result['temperatures']['readings'] = [
                {'chip': identifier(chip), 'label': identifier(item.label), 'temperatureC': number(item.current)}
                for chip, items in readings.items() for item in items][:32]
            result['temperatures']['status'] = 'ok' if readings else 'unavailable'
        except (OSError, AttributeError, psutil.Error):
            pass
        try:
            completed = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2, check=False)
            if completed.returncode == 0 and len(completed.stdout) <= 8192:
                for line in completed.stdout.splitlines()[:16]:
                    fields = line.split(',')
                    if len(fields) != 5:
                        continue
                    values = []
                    for field in fields:
                        try:
                            values.append(number(float(field.strip())))
                        except ValueError:
                            values.append(None)
                    result['gpu']['devices'].append(dict(zip(
                        ('index', 'utilizationPercent', 'memoryUsedMiB', 'memoryTotalMiB', 'temperatureC'), values)))
                    result['gpu']['devices'][-1]['memoryTemperatureC'] = None
                result['gpu']['status'] = 'ok' if result['gpu']['devices'] else 'unavailable'
        except (OSError, subprocess.TimeoutExpired):
            pass
        if result['gpu']['devices']:
            try:
                temperatures = subprocess.run(['nvidia-smi', '--query-gpu=index,temperature.memory',
                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=1, check=False)
                if temperatures.returncode == 0 and len(temperatures.stdout) <= 8192:
                    for line in temperatures.stdout.splitlines()[:16]:
                        fields = line.split(',')
                        if len(fields) != 2:
                            continue
                        try:
                            index, temperature = (number(float(field.strip())) for field in fields)
                        except ValueError:
                            continue
                        for device in result['gpu']['devices']:
                            if device['index'] == index:
                                device['memoryTemperatureC'] = temperature
            except (OSError, subprocess.TimeoutExpired):
                pass
        now = time.monotonic()
        current = {}
        try:
            processes = [client.process] + client.process.children(recursive=True)
            result['processLimitReached'] = len(processes) > 128
        except (OSError, psutil.Error):
            processes = [client.process]
            result['processErrors'] += 1
        for process in processes[:128]:
            try:
                with process.oneshot():
                    created = process.create_time()
                    if process.pid == client.pid and abs(created - client.created) > .1:
                        raise RuntimeError('Inspection target identity changed')
                    cpu = process.cpu_times()
                    total = cpu.user + cpu.system
                    memory = process.memory_info()
                    name = process.name()
                    # psutil cannot recover multiprocessing logical names on every Linux host.
                    role = 'MAIN' if process.pid == client.pid else 'TRADEMANAGER' if name.upper() == 'TRADEMANAGER' else 'child'
                private = None
                try:
                    private = number(process.memory_full_info().uss)
                except (OSError, AttributeError, psutil.Error):
                    pass
                key = (process.pid, created)
                old = self.previous.get(key)
                percent = max(0, 100 * (total - old[1]) / (now - old[0])) if old and now > old[0] else None
                current[key] = (now, total)
                result['processes'].append({'pid': process.pid, 'created': created, 'role': role,
                    'cpuPercent': percent, 'rssBytes': number(memory.rss), 'privateBytes': private})
            except (OSError, psutil.Error):
                result['processErrors'] += 1
        self.previous = current
        return result


class PaperSampler:
    def __init__(self, root, pid, created, symbols, budget):
        import fcntl
        self.directory = Path(root) / 'logs/live/core'
        if not self.directory.is_dir():
            raise RuntimeError('Existing paper log directory required')
        self.pid, self.created, self.symbols = pid, created, set(symbols) | {'RKLBUSDT'}
        self.budget, self.resources = budget, Resources()
        self.lock = (self.directory / 'paper_samples.lock').open('a', encoding='ascii')
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.lock.close()
            raise RuntimeError('Another paper inspection sampler owns the singleton lock') from None
        from common.logs.archive import Archive
        try:
            self.archive = Archive(root, 'live')
            initialBytes = budget()
            self.budget = lambda: (self.archive.status()['totalBytes'] if self.archive.status()['ready'] else initialBytes)
            self.lastPath = None
            self.lastObserved = None
            self._recoverClosed()
        except BaseException:
            if hasattr(self, 'archive'):
                self.archive.close()
            self.lock.close()
            raise

    def _recoverClosed(self):
        """Hand only this sampler's closed UTC files to the generic archive."""
        now = time.time()
        for path in self.directory.glob('paper_samples_*.jsonl'):
            match = re.fullmatch(r'paper_samples_(\d{8})\.jsonl', path.name)
            if match is None or path.is_symlink() or not path.is_file():
                continue
            try:
                day = datetime.strptime(match[1], '%Y%m%d').replace(tzinfo = timezone.utc)
            except ValueError:
                continue
            end = day.timestamp() + 86400
            if end <= now:
                # The archive captures size and identity together, and safely
                # rejects a source already removed by another archive worker.
                self.archive.register(path, 'normal', end)

    def record(self, client, *, outcome, reason, missing, completed, elapsed=None,
               analyzer=None, diagnostic=None, measurement=None):
        if outcome not in ('ok', 'skipped', 'failure', 'complete') or reason not in (
                'sample', 'read_only_query_timeout', 'checked_loopback_gui_listener_contention',
                'monitor_failure', 'original_target_exited', 'duration_complete'):
            raise ValueError('Unknown inspection outcome')
        observed = time.time()
        analyzer = analyzer if isinstance(analyzer, dict) else {}
        diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
        measurement = measurement if isinstance(measurement, dict) else {}
        guard = measurement.get('measurement', {})
        guard = guard if isinstance(guard, dict) else {}
        accounts = diagnostic.get('accounts', {}).get('items', [])
        accounts = {row['id']: row for row in accounts if isinstance(row, dict) and row.get('id') in ACCOUNT_IDS[:3]}
        rows = list(diagnostic.get('analysis', [])) + [row for row in measurement.get('analysis', [])
                if isinstance(row, dict) and row.get('symbol') == 'RKLBUSDT']
        analysis = [value for row in rows[:52] if (value := analysis_sample(row, self.symbols)) is not None]
        observations = guard.get('virtual_observations', {})
        observations = observations if isinstance(observations, dict) else {}
        record = {'schemaVersion': 1, 'event': 'paper_inspection_sample',
            'epoch': int(observed // INTERVAL) * INTERVAL, 'observedEpochSeconds': observed,
            'pid': self.pid, 'created': self.created, 'intervalSeconds': INTERVAL,
            'outcome': outcome, 'reason': reason, 'missingSamples': missing, 'completedSamples': completed,
            'sampleElapsed_ms': number(elapsed), 'nAnalyzers': number(analyzer.get('nAnalyzers')),
            'nRunningAnalyzers': number(analyzer.get('nRunningAnalyzers')), 'expectedAnalyzers': number(analyzer.get('nAnalyzers')),
            'accounts': [account_sample(accounts.get(name), name, self.symbols) for name in ACCOUNT_IDS[:3]] +
                [account_sample(measurement, ACCOUNT_IDS[3], self.symbols, guard)],
            'measurement': {'exists': boolean(measurement.get('exists')), 'armed': boolean(guard.get('armed')),
                            'observations': {key: number(observations.get(key)) for key in OBSERVATIONS}},
            'analysis': analysis, 'resources': self.resources.sample(client)}
        encoded = (json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')
        if len(encoded) > MAX_LINE:
            raise RuntimeError('Inspection sample exceeds bounded record size')
        total = self.budget()
        path = self.directory / ('paper_samples_' + datetime.fromtimestamp(observed, timezone.utc).strftime('%Y%m%d') + '.jsonl')
        archive = getattr(self, 'archive', None)
        if archive is not None and self.lastPath is not None and self.lastPath != path:
            archive.seal(self.lastPath, 'normal', self.lastObserved)
        size = path.stat().st_size if path.exists() else 0
        if size + len(encoded) > MAX_DAY or total + len(encoded) >= MAX_LOGS:
            raise RuntimeError('Inspection log budget reached; no deletion attempted')
        with path.open('ab') as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if archive is not None:
            # Keep a writing file active even when a sample begun before UTC
            # midnight finishes afterwards. Rollover seals it after the write;
            # startup registration above recovers closed days after a restart.
            archive.observe(path, size + len(encoded))
            self.lastPath, self.lastObserved = path, observed

    def close(self):
        archive = getattr(self, 'archive', None)
        if archive is not None:
            # Today's UTC file remains appendable by a subsequent sampler.
            # Rollover seals it; startup registers only already closed UTC days.
            archive.close()
        if not self.lock.closed:
            self.lock.close()
