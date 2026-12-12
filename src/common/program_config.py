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


def normalizeProgramConfig(config, programID, commonAuthKey):
    if programID not in _PROGRAM_PORTS:
        raise ValueError('Unknown program ID')
    if not isinstance(config, dict):
        raise ValueError('Program configuration must be an object')
    result = config.copy()

    #---Application and Worker Settings
    for name, default in (('SACMaxAttempts', 10), ('nAnalyzers', 1), ('nSimulators', 1)):
        value = config.get(name, default)
        result[name] = value if isinstance(value, int) and value >= 1 else default
    interval = config.get('SACInterval_s', 0.2)
    result['SACInterval_s'] = interval if type(interval) in (int, float) and interval > 0 else 0.1

    #---IPC Defaults and Local Overrides
    localIPC = config.get('IPC', {})
    if not isinstance(localIPC, dict):
        raise ValueError('IPC must be an object')
    defaultPeers = {peerID: {'host': '127.0.0.1', 'port': port}
                    for peerID, port in _PROGRAM_PORTS.items() if peerID != programID}
    socketConfig = {'enabled':             True,
                    'programID':           programID,
                    'host':                '127.0.0.1',
                    'port':                _PROGRAM_PORTS[programID],
                    'peers':               defaultPeers,
                    'authKey':             commonAuthKey,
                    'connectTimeout_s':    2.0,
                    'requestTimeout_s':    10.0,
                    'reconnectInterval_s': 1.0,
                    'maxMessageBytes':     16 * 1024 * 1024}
    socketConfig.update(localIPC)
    if type(socketConfig['enabled']) is not bool or socketConfig['programID'] != programID:
        raise ValueError('IPC.enabled must be a boolean and IPC.programID must match the entry point')
    _validateEndpoint(socketConfig, 'IPC')
    _validateAuthKey(socketConfig['authKey'])
    peers = socketConfig['peers']
    if not isinstance(peers, dict):
        raise ValueError('IPC.peers must be an object')
    for peerID, endpoint in peers.items():
        if peerID not in _PROGRAM_PORTS or peerID == programID:
            raise ValueError('IPC.peers must contain only remote program IDs')
        _validateEndpoint(endpoint, f'IPC.peers.{peerID}')
    for name in ('connectTimeout_s', 'requestTimeout_s', 'reconnectInterval_s'):
        seconds = socketConfig[name]
        if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
            raise ValueError(f'IPC.{name} must be a finite positive number')
    size = socketConfig['maxMessageBytes']
    if type(size) is not int or not 1 <= size <= 0xffffffff:
        raise ValueError('IPC.maxMessageBytes must be an integer between 1 and 4294967295')
    result['IPC'] = socketConfig
    return result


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
    configRoot = Path(pathProject) / 'sys' / 'configs'
    commonPath = configRoot / 'common' / 'prog.config'
    family, role = programID.split('-')
    localPath = configRoot / family / role / 'prog.config'
    with _configLock():
        common = _readConfig(commonPath)
        commonIPC = common.get('IPC', {})
        if not isinstance(commonIPC, dict):
            raise ValueError('Common IPC must be an object')
        newKey = 'authKey' not in commonIPC
        authKey = secrets.token_hex(32) if newKey else commonIPC['authKey']
        _validateAuthKey(authKey)
        local = _readConfig(localPath)
        config = normalizeProgramConfig(local, programID, authKey)
        if newKey:
            _writeConfig(commonPath, {**common, 'IPC': {**commonIPC, 'authKey': authKey}})
        #Keep inherited credentials in the common file so key rotation takes
        #effect at the next launch. Explicit local overrides stay in their file.
        savedIPC = config['IPC'].copy()
        if 'authKey' not in local.get('IPC', {}):
            del savedIPC['authKey']
        saved = {**config, 'IPC': savedIPC}
        if saved != local:
            _writeConfig(localPath, saved)
    return config
