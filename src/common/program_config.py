#Python Modules
import ipaddress
import json
import math
import os
import secrets
import tempfile
from contextlib import contextmanager
from pathlib import Path


#Program Constants
_PROGRAM_PORTS = {'live-core':     48100,
                  'live-gui':      48101,
                  'research-core': 48102,
                  'research-gui':  48103}
_CORE_DEFAULTS = {'CLI': {'historySize': 100, 'autoComplete': True, 'showCriticalErrors': True},
                  'Logging': {'level': 'INFO', 'maxFileSize_MB': 100, 'retentionDays': 7,
                              'traceRetentionDays': 1, 'abnormalRetentionDays': 90, 'maxTotalLogs_GB': 20,
                              'queueSize': 10000, 'flushInterval_s': 1.0},
                  'LogViewer': {'initialLines': 200, 'refreshInterval_ms': 100}}
_LOG_LEVELS = ('TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
_NNA_BATCH_MODES = ('IMMEDIATE', 'FIXED', 'EXTENSIVE', 'DYNAMIC')
_NNA_BATCH_MODE_ALIASES = {'ADAPTIVE': 'EXTENSIVE', 'QUEUE': 'DYNAMIC'}
_NNA_BATCH_SETTINGS_DEFAULTS = {
    'IMMEDIATE': {},
    'FIXED': {'period_ms': 100},
    'EXTENSIVE': {'idle_ms': 10, 'maxWait_ms': 100},
    'DYNAMIC': {'queueWindow': 32, 'batchWindow': 8, 'batchWeight': 10, 'maxWait_ms': 100},
}


#Configuration Validation -------------------------------------------------------------------------------
def _validateAuthKey(authKey):
    if not isinstance(authKey, str) or len(authKey.encode('utf-8')) < 32:
        raise ValueError('IPC.authKey must contain at least 32 UTF-8 bytes')


def _validateNnaBatchMode(mode):
    if not isinstance(mode, str):
        raise ValueError('nnaBatchMode must be one of IMMEDIATE, FIXED, EXTENSIVE, DYNAMIC')
    mode = _NNA_BATCH_MODE_ALIASES.get(mode, mode)
    if mode not in _NNA_BATCH_MODES:
        raise ValueError('nnaBatchMode must be one of IMMEDIATE, FIXED, EXTENSIVE, DYNAMIC')
    return mode


def _defaultNnaBatchMode(config):
    if 'nnaBatchMode' in config:
        return _validateNnaBatchMode(config['nnaBatchMode'])
    return 'FIXED' if 'nnaBatchPeriod_ms' in config else 'IMMEDIATE'


def normalizeNnaBatchSettings(settings = None, period_ms = 100):
    rawSettings = {} if settings is None else settings
    if not isinstance(rawSettings, dict):
        raise ValueError('nnaBatchSettings must be an object')
    settings = {mode: defaults.copy() for mode, defaults in _NNA_BATCH_SETTINGS_DEFAULTS.items()}
    canonicalSettings = {}
    for oldMode, canonicalMode in _NNA_BATCH_MODE_ALIASES.items():
        if oldMode in rawSettings:
            if not isinstance(rawSettings[oldMode], dict):
                raise ValueError(f'nnaBatchSettings.{oldMode} must be an object')
            canonicalSettings[canonicalMode] = rawSettings[oldMode]
    for mode in _NNA_BATCH_MODES:
        if mode in rawSettings:
            values = rawSettings[mode]
            if not isinstance(values, dict):
                raise ValueError(f'nnaBatchSettings.{mode} must be an object')
            canonicalSettings[mode] = {**canonicalSettings.get(mode, {}), **values}
    for mode, values in rawSettings.items():
        if mode not in settings and mode not in _NNA_BATCH_MODE_ALIASES:
            raise ValueError(f'nnaBatchSettings contains unknown mode: {mode}')
    for mode, values in canonicalSettings.items():
        if not isinstance(values, dict):
            raise ValueError(f'nnaBatchSettings.{mode} must be an object')
        for name in values:
            if name not in _NNA_BATCH_SETTINGS_DEFAULTS[mode]:
                raise ValueError(f'nnaBatchSettings.{mode}.{name} is not a supported setting')
        settings[mode].update(values)

    if type(period_ms) not in (int, float) or not 0 <= period_ms < math.inf:
        raise ValueError('nnaBatchPeriod_ms must be a finite nonnegative number')
    if not (isinstance(rawSettings.get('FIXED'), dict) and 'period_ms' in rawSettings['FIXED']):
        settings['FIXED']['period_ms'] = period_ms

    period = settings['FIXED'].get('period_ms')
    if type(period) not in (int, float) or not 0 <= period < math.inf:
        raise ValueError('nnaBatchSettings.FIXED.period_ms must be a finite nonnegative number')
    settings['FIXED']['period_ms'] = period
    extensive = settings['EXTENSIVE']
    idle, maximum = extensive.get('idle_ms'), extensive.get('maxWait_ms')
    if (type(idle) not in (int, float) or not 0 <= idle < math.inf
            or type(maximum) not in (int, float) or not 0 < maximum < math.inf or idle > maximum):
        raise ValueError('nnaBatchSettings.EXTENSIVE requires finite idle_ms <= positive maxWait_ms')
    queue = settings['DYNAMIC']
    for name in ('queueWindow', 'batchWindow'):
        if type(queue.get(name)) is not int or queue[name] <= 0:
            raise ValueError(f'nnaBatchSettings.DYNAMIC.{name} must be a positive integer')
    weight, maximum = queue.get('batchWeight'), queue.get('maxWait_ms')
    if (type(weight) not in (int, float) or not 0 < weight < math.inf
            or type(maximum) not in (int, float) or not 0 < maximum < math.inf):
        raise ValueError('nnaBatchSettings.DYNAMIC.batchWeight and maxWait_ms must be finite positive numbers')
    return settings


def _validateEndpoint(endpoint, field):
    if not isinstance(endpoint, dict):
        raise ValueError(f'{field} must be an object')
    host = endpoint.get('host')
    if host != 'localhost':
        try:
            loopback = isinstance(host, str) and ipaddress.IPv4Address(host).is_loopback
        except ipaddress.AddressValueError:
            loopback = False
        if not loopback:
            raise ValueError(f'{field}.host must be an IPv4 loopback address or localhost')
    port = endpoint.get('port')
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError(f'{field}.port must be an integer between 1 and 65535')


def _normalizeSharedConfig(config, commonAuthKey):
    if not isinstance(config, dict):
        raise ValueError('Program configuration must be an object')
    result = config.copy()
    from common.diagnostics.settings import normalize as normalizeDiagnostics
    diagnostics = config.get('diagnostics', {})
    if not isinstance(diagnostics, dict):
        raise ValueError('diagnostics must be an object')
    result['diagnostics'] = normalizeDiagnostics(diagnostics)

    #[1]: Normalize settings shared by all four programs.
    for name, default in (('SACMaxAttempts', 10), ('nAnalyzers', 1), ('nSimulators', 1)):
        value = config.get(name, default)
        result[name] = value if isinstance(value, int) and value >= 1 else default
    interval = config.get('SACInterval_s', 0.2)
    result['SACInterval_s'] = interval if type(interval) in (int, float) and interval > 0 else 0.1

    #[2]: Keep one shared endpoint map and preserve unknown IPC fields.
    commonIPC = config.get('IPC', {})
    if not isinstance(commonIPC, dict):
        raise ValueError('IPC must be an object')
    socketConfig = {'host':                '127.0.0.1',
                    'ports':               _PROGRAM_PORTS.copy(),
                    'authKey':             commonAuthKey,
                    'connectTimeout_s':    2.0,
                    'requestTimeout_s':    10.0,
                    'reconnectInterval_s': 1.0,
                    'prdResyncInterval_s': 5.0,
                    'maxMessageBytes':     16 * 1024 * 1024}
    socketConfig.update(commonIPC)
    socketConfig.pop('enabled', None)
    ports = socketConfig['ports']
    if not isinstance(ports, dict) or set(ports) != set(_PROGRAM_PORTS):
        raise ValueError('IPC.ports must contain exactly the four program IDs')
    for programID, port in ports.items():
        _validateEndpoint({'host': socketConfig['host'], 'port': port}, f'IPC.ports.{programID}')
    if len(set(ports.values())) != len(ports):
        raise ValueError('IPC.ports must use a different port for each program')
    _validateAuthKey(socketConfig['authKey'])
    for name in ('connectTimeout_s', 'requestTimeout_s', 'reconnectInterval_s', 'prdResyncInterval_s'):
        seconds = socketConfig[name]
        if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
            raise ValueError(f'IPC.{name} must be a finite positive number')
    size = socketConfig['maxMessageBytes']
    if type(size) is not int or not 1 <= size <= 0xffffffff:
        raise ValueError('IPC.maxMessageBytes must be an integer between 1 and 4294967295')
    result['IPC'] = socketConfig
    return result


def _normalizeCoreConfig(config):
    result = config.copy()
    for section, defaults in _CORE_DEFAULTS.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f'{section} must be an object')
        normalized = defaults.copy()
        normalized.update(values)
        if (section == 'Logging' and values.get('retentionDays') == 30
                and 'traceRetentionDays' not in values and 'abnormalRetentionDays' not in values):
            normalized['retentionDays'] = 7
        result[section] = normalized

    cli = result['CLI']
    if type(cli['historySize']) is not int or cli['historySize'] <= 0:
        raise ValueError('CLI.historySize must be a positive integer')
    for name in ('autoComplete', 'showCriticalErrors'):
        if type(cli[name]) is not bool:
            raise ValueError(f'CLI.{name} must be a boolean')

    logging = result['Logging']
    if logging['level'] not in _LOG_LEVELS:
        raise ValueError('Logging.level must be a known log level')
    for name in ('maxFileSize_MB', 'flushInterval_s', 'maxTotalLogs_GB'):
        value = logging[name]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f'Logging.{name} must be a finite positive number')
    for name in ('retentionDays', 'traceRetentionDays', 'abnormalRetentionDays', 'queueSize'):
        if type(logging[name]) is not int or logging[name] <= 0:
            raise ValueError(f'Logging.{name} must be a positive integer')

    viewer = result['LogViewer']
    if type(viewer['initialLines']) is not int or not 1 <= viewer['initialLines'] <= 5000:
        raise ValueError('LogViewer.initialLines must be an integer between 1 and 5000')
    interval = viewer['refreshInterval_ms']
    if type(interval) not in (int, float) or not 20 <= interval <= 10000:
        raise ValueError('LogViewer.refreshInterval_ms must be between 20 and 10000')
    return result


def _selectProgramConfig(shared, programID):
    config       = shared.copy()
    if programID == 'live-core':
        if 'nnaBatchSettings' in config and config['nnaBatchSettings'] is None:
            raise ValueError('nnaBatchSettings must be an object when specified')
        count = config.get('nAnalyzers', 1)
        config['nAnalyzers'] = max(1, min(20, count)) if type(count) is int else 1
        config['nnaBatchMode'] = _defaultNnaBatchMode(config)
        config['nnaBatchSettings'] = normalizeNnaBatchSettings(config.get('nnaBatchSettings'),
                                                               config.get('nnaBatchPeriod_ms', 100))
        config['nnaBatchPeriod_ms'] = config['nnaBatchSettings']['FIXED']['period_ms']
    socketConfig = shared['IPC'].copy()
    ports        = socketConfig['ports']

    #[1]: Derive listen and peer endpoints from the same shared port map.
    socketConfig['programID'] = programID
    socketConfig['port']      = ports[programID]
    socketConfig['peers']     = {peerID: {'host': socketConfig['host'], 'port': port}
                               for peerID, port in ports.items() if peerID != programID}
    config['IPC'] = socketConfig
    return config


def normalizeProgramConfig(config, programID, commonAuthKey):
    if programID not in _PROGRAM_PORTS:
        raise ValueError('Unknown program ID')
    shared = _normalizeSharedConfig(config, commonAuthKey)
    return _selectProgramConfig(shared, programID)


#Configuration File Access ------------------------------------------------------------------------------
def _readConfig(path):
    try:
        with path.open(encoding = 'utf-8') as stream:
            config = json.load(stream)
    except FileNotFoundError:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return config


def _writeConfig(path, config):
    path.parent.mkdir(parents = True, exist_ok = True)
    descriptor, temporaryName = tempfile.mkstemp(dir = path.parent)
    temporaryPath = Path(temporaryName)
    try:
        with os.fdopen(descriptor, 'w', encoding = 'utf-8') as stream:
            json.dump(config, stream, ensure_ascii = False, indent = 4)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok = True)


@contextmanager
def _configLock():
    #All four entry points share this existing file. Lock beyond EOF on Windows
    #so imports can still read the module while a MAIN initializes the shared key.
    with open(__file__, 'rb') as lockFile:
        if os.name == 'nt':
            import msvcrt
            lockFile.seek(1 << 30)
            msvcrt.locking(lockFile.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lockFile.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                msvcrt.locking(lockFile.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lockFile.fileno(), fcntl.LOCK_UN)


#Program Configuration Initialization -------------------------------------------------------------------
def _mergeConfig(original, overrides):
    result = original.copy()
    for name, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(name), dict):
            result[name] = _mergeConfig(result[name], value)
        else:
            result[name] = value
    return result


def _systemConfigPaths(pathProject):
    configPath = Path(pathProject) / 'sys' / 'configs'
    commonPath = configPath / 'common' / 'system.config'
    rolePaths  = {programID: configPath.joinpath(*programID.split('-'), 'system.config')
                  for programID in _PROGRAM_PORTS}
    return commonPath, rolePaths


def loadProgramConfig(pathProject, programID):
    if programID not in _PROGRAM_PORTS:
        raise ValueError('Unknown program ID')
    commonPath, rolePaths = _systemConfigPaths(pathProject)
    legacyPath = commonPath.with_name('prog.config')
    with _configLock():
        #[1]: Existing new settings take precedence over legacy values.
        commonExists = commonPath.exists()
        legacyExists = legacyPath.exists()
        common    = _readConfig(commonPath)
        legacy    = _readConfig(legacyPath) if legacyExists else {}
        merged    = _mergeConfig(legacy, common)
        roles     = {roleID: _readConfig(path) for roleID, path in rolePaths.items()}
        roleExists = {roleID: path.exists() for roleID, path in rolePaths.items()}
        liveConfig = roles['live-core'].copy()
        if 'nnaBatchSettings' in liveConfig and liveConfig['nnaBatchSettings'] is None:
            raise ValueError('nnaBatchSettings must be an object when specified')
        count      = liveConfig.get('nAnalyzers', merged.get('nAnalyzers', 1))
        liveConfig['nAnalyzers'] = max(1, min(20, count)) if type(count) is int else 1
        liveConfig['nnaBatchMode'] = _defaultNnaBatchMode(liveConfig)
        liveConfig['nnaBatchSettings'] = normalizeNnaBatchSettings(
            liveConfig.get('nnaBatchSettings'), liveConfig.get('nnaBatchPeriod_ms', 100))
        liveConfig['nnaBatchPeriod_ms'] = liveConfig['nnaBatchSettings']['FIXED']['period_ms']
        updatedRoles = roles.copy()
        updatedRoles['live-core'] = liveConfig
        for roleID in ('live-core', 'research-core'):
            updatedRoles[roleID] = _normalizeCoreConfig(updatedRoles[roleID])
        merged.pop('nAnalyzers', None)
        commonIPC = merged.get('IPC', {})
        if not isinstance(commonIPC, dict):
            raise ValueError('Common IPC must be an object')
        authKey = commonIPC['authKey'] if 'authKey' in commonIPC else secrets.token_hex(32)
        shared  = _normalizeSharedConfig(merged, authKey)
        shared.pop('nAnalyzers', None)

        #[2]: Validate everything before writing; commit roles before removing legacy.
        for roleID, path in rolePaths.items():
            invalidCountType = roleID == 'live-core' and type(roles[roleID].get('nAnalyzers')) is not int
            persistedRole = updatedRoles[roleID]
            if roleID == 'live-core':
                persistedRole = persistedRole.copy()
                persistedRole.pop('nnaBatchPeriod_ms', None)
            if not roleExists[roleID] or invalidCountType or persistedRole != roles[roleID]:
                _writeConfig(path, persistedRole)
        if legacyExists or not commonExists or shared != common:
            _writeConfig(commonPath, shared)
        if legacyExists:
            legacyPath.unlink()
        runtime = _mergeConfig(shared, updatedRoles[programID])
        for name in ('IPC', 'marketDB', 'diagnostics'):
            if name in shared:
                runtime[name] = shared[name]
            else:
                runtime.pop(name, None)
        runtime['nAnalyzers'] = liveConfig['nAnalyzers']
    return _selectProgramConfig(runtime, programID)


def saveAnalyzerCount(pathProject, nAnalyzers):
    #[1]: Only update Live Core's value while holding the shared config lock.
    if type(nAnalyzers) is not int or not 1 <= nAnalyzers <= 20:
        raise ValueError('nAnalyzers must be an integer between 1 and 20')
    _, rolePaths = _systemConfigPaths(pathProject)
    livePath = rolePaths['live-core']
    with _configLock():
        live = _readConfig(livePath)
        if type(live.get('nAnalyzers')) is int and live['nAnalyzers'] == nAnalyzers:
            return
        live['nAnalyzers'] = nAnalyzers
        _writeConfig(livePath, live)
