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


#Configuration Validation -------------------------------------------------------------------------------
def _validateAuthKey(authKey):
    if not isinstance(authKey, str) or len(authKey.encode('utf-8')) < 32:
        raise ValueError('IPC.authKey must contain at least 32 UTF-8 bytes')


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


def _selectProgramConfig(shared, programID):
    config       = shared.copy()
    if programID == 'live-core':
        count = config.get('nAnalyzers', 1)
        config['nAnalyzers'] = max(1, min(20, count)) if type(count) is int else 1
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
def loadProgramConfig(pathProject, programID):
    if programID not in _PROGRAM_PORTS:
        raise ValueError('Unknown program ID')
    commonPath = Path(pathProject) / 'sys' / 'configs' / 'common' / 'prog.config'
    with _configLock():
        #[1]: All entry points read and update only the original common file.
        common    = _readConfig(commonPath)
        commonIPC = common.get('IPC', {})
        if not isinstance(commonIPC, dict):
            raise ValueError('Common IPC must be an object')
        authKey = commonIPC['authKey'] if 'authKey' in commonIPC else secrets.token_hex(32)
        shared  = _normalizeSharedConfig(common, authKey)

        #[2]: Validate every shared endpoint before persisting defaults or a key.
        if shared != common:
            _writeConfig(commonPath, shared)
    return _selectProgramConfig(shared, programID)


def saveAnalyzerCount(pathProject, nAnalyzers):
    #[1]: Only update this value while holding the existing shared config lock.
    if type(nAnalyzers) is not int or not 1 <= nAnalyzers <= 20:
        raise ValueError('nAnalyzers must be an integer between 1 and 20')
    commonPath = Path(pathProject) / 'sys' / 'configs' / 'common' / 'prog.config'
    with _configLock():
        common = _readConfig(commonPath)
        if type(common.get('nAnalyzers')) is int and common['nAnalyzers'] == nAnalyzers:
            return
        common['nAnalyzers'] = nAnalyzers
        _writeConfig(commonPath, common)
