"""Bounded project-local activation-file loading and GUI-compatible decryption."""
import base64
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import time

import bcrypt
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from live.core.cli.launch import identifier

_MAX_BYTES = 16384
_MAX_ENTRIES = 1024

_ACTIVATION_ERROR_STAGES = frozenset(('CLIENT_SETUP', 'GET_ACCOUNT', 'GET_API_PERMISSIONS'))
_ACTIVATION_ERROR_CODES = frozenset(('TIMESTAMP_REJECTED', 'SIGNATURE_REJECTED', 'API_KEY_REJECTED',
                                    'API_ACCESS_DENIED', 'RATE_LIMITED', 'NETWORK_TIMEOUT',
                                    'NETWORK_UNAVAILABLE', 'INVALID_RESPONSE', 'UNEXPECTED_ERROR'))


def safeActivationError(result):
    """Return only fixed activation diagnostics; never forward exchange messages."""
    if (not isinstance(result, dict) or result.get('failType') != 'ACTIVATIONERROR' or
            type(result.get('errorStage')) is not str or result['errorStage'] not in _ACTIVATION_ERROR_STAGES or
            type(result.get('errorCode')) is not str or result['errorCode'] not in _ACTIVATION_ERROR_CODES):
        return {}
    return {name: result[name] for name in ('errorStage', 'errorCode')}


def _checkedStat(path, directory = False):
    info = os.lstat(path)
    if (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400 or
            not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))):
        raise ValueError('Unsafe activation file location')
    return info


def _payload(data):
    if not isinstance(data, dict):
        raise ValueError('Invalid activation file')
    encryption = data.get('encryption')
    if not isinstance(encryption, dict):
        raise ValueError('Invalid activation file')
    for key, expected in (('scrypt_n', 2**17), ('scrypt_r', 8), ('scrypt_p', 1)):
        if type(encryption.get(key)) is not int or encryption[key] != expected:
            raise ValueError('Unsupported activation encryption')
    try:
        saltText = encryption['salt_b64']
        if not isinstance(saltText, str) or len(saltText) != 24:
            raise ValueError()
        salt = base64.b64decode(saltText, validate = True)
        if len(salt) != 16 or base64.b64encode(salt).decode('ascii') != saltText:
            raise ValueError()
        for key in ('apiKey', 'secretKey'):
            token = data[key]
            if not isinstance(token, str) or not 100 <= len(token) <= 4096:
                raise ValueError()
            decoded = base64.b64decode(token, altchars = b'-_', validate = True)
            if len(decoded) < 73 or decoded[0] != 0x80:
                raise ValueError()
    except (KeyError, ValueError, TypeError):
        raise ValueError('Invalid activation file') from None
    return {'encryption': dict(encryption), 'apiKey': data['apiKey'], 'secretKey': data['secretKey']}


def _uniqueObject(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Invalid activation file')
        result[key] = value
    return result


def _readLocalFile(path):
    before = _checkedStat(path)
    if before.st_size > _MAX_BYTES:
        raise ValueError('Activation file exceeds size limit')
    with open(path, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
            raise ValueError('Unsafe activation file location')
        raw = stream.read(_MAX_BYTES + 1)
    after = _checkedStat(path)
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        raise ValueError('Unsafe activation file location')
    if len(raw) > _MAX_BYTES:
        raise ValueError('Activation file exceeds size limit')
    return json.loads(raw.decode('utf-8'), object_pairs_hook = _uniqueObject)


def _projectDirectory(pathProject):
    project = Path(os.path.abspath(os.fspath(pathProject)))
    for parent in reversed((project,) + tuple(project.parents)):
        _checkedStat(parent, directory = True)
    return project


def _directory(project, parts, create = False):
    directory = project
    for part in parts:
        directory /= part
        try:
            _checkedStat(directory, directory = True)
        except FileNotFoundError:
            if not create:
                return None
            directory.mkdir(mode = 0o700, exist_ok = True)
            _checkedStat(directory, directory = True)
    return directory


def _scanAAF(directory, localID):
    records, names = [], set()
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= _MAX_ENTRIES:
                raise ValueError('Activation directory exceeds entry limit')
            names.add(entry.name)
            if not entry.name.lower().endswith('.aaf'):
                continue
            if Path(entry.name).name != entry.name or '/' in entry.name or '\\' in entry.name:
                raise ValueError('Unsafe activation file location')
            record = _readLocalFile(directory / entry.name)
            if not isinstance(record, dict):
                raise ValueError('Invalid activation file')
            if record.get('localID') != localID:
                continue
            timestamp = record.get('generationTime_ns')
            if type(timestamp) is not int or not 0 <= timestamp <= 2**63 - 1:
                raise ValueError('Invalid activation file')
            records.append((timestamp, _payload({
                'encryption': {key: record.get(key) for key in ('scrypt_n', 'scrypt_r', 'scrypt_p', 'salt_b64')},
                'apiKey': record.get('api_key_encrypted'), 'secretKey': record.get('secret_key_encrypted')})))
    return records, names


def readAAF(pathProject, localID):
    """Return the latest exact-ID AAF as activation IPC parameters, or raise ValueError."""
    if not isinstance(localID, str) or not localID or len(localID) > 100:
        raise ValueError('Invalid account identifier')
    try:
        project = _projectDirectory(pathProject)
        directory = _directory(project, ('sys', 'data', 'common', 'aaf'))
        records = _scanAAF(directory, localID)[0] if directory is not None else []
        if not records:
            directory = _directory(project, ('sys', 'data'))
            records = _scanAAF(directory, localID)[0] if directory is not None else []
        if not records:
            raise ValueError('No local activation file found')
        latest = max(timestamp for timestamp, _ in records)
        candidates = [payload for timestamp, payload in records if timestamp == latest]
        if len(candidates) != 1:
            raise ValueError('Ambiguous activation files')
        return candidates[0]
    except (OSError, TypeError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError('Unable to read local activation file') from None


def _checkAccount(pathProject, localID, password):
    """Check existing account credentials without creating or changing an account DB."""
    try:
        project = _projectDirectory(pathProject)
        database = None
        for parts in (('sys', 'data', 'live', 'core', 'tm'), ('sys', 'data', 'db')):
            directory = _directory(project, parts)
            if directory is None:
                continue
            candidate = directory / 'atmTheta_accounts.db'
            try:
                _checkedStat(candidate)
            except FileNotFoundError:
                continue
            database = candidate
            break
        if database is None:
            return
        connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri = True, timeout = 1)
        try:
            connection.execute('PRAGMA query_only = ON')
            connection.execute('PRAGMA trusted_schema = OFF')
            rows = connection.execute('SELECT localID, accountType, hashedPassword FROM accountDescriptions '
                                      'WHERE localID = ? LIMIT 2', (localID,)).fetchall()
        finally:
            connection.close()
        if not rows:
            return
        if len(rows) != 1 or rows[0][0] != localID or rows[0][1] != 'ACTUAL':
            raise ValueError('Existing account is not an actual account')
        hashedPassword = rows[0][2]
        if isinstance(hashedPassword, str):
            hashedPassword = hashedPassword.encode('ascii')
        if not isinstance(hashedPassword, bytes) or not bcrypt.checkpw(password.encode('utf-8'), hashedPassword):
            raise ValueError('Existing account password verification failed')
    except Exception:
        raise ValueError('Unable to verify existing account credentials') from None


def generateAAF(pathProject, localID, password, apiKey, secretKey) -> Path:
    """Generate a GUI-compatible local activation file without overwriting an existing file."""
    localID = identifier(localID)
    try:
        passwordBytes = password.encode('utf-8') if isinstance(password, str) else b''
    except UnicodeError:
        raise ValueError('Invalid activation password') from None
    if not 1 <= len(passwordBytes) <= 72:
        raise ValueError('Activation password must contain 1..72 UTF-8 bytes')
    if any(not isinstance(key, str) or re.fullmatch(r'[!-~]{64}', key) is None for key in (apiKey, secretKey)):
        raise ValueError('API and secret keys must each contain 64 printable ASCII characters without spaces')
    _checkAccount(pathProject, localID, password)
    temporaryPath = None
    try:
        project = _projectDirectory(pathProject)
        directory = _directory(project, ('sys', 'data', 'common', 'aaf'), create = True)
        directoryInfo = _checkedStat(directory, directory = True)
        records, names = _scanAAF(directory, localID)
        # Reserve an entry for staging and one for publication on hard-link platforms.
        if len(names) > _MAX_ENTRIES - 2:
            raise ValueError('Activation directory exceeds generation entry limit')
        timestamp = max(time.time_ns(), max((stamp for stamp, _ in records), default = -1) + 1)
        if not 0 <= timestamp <= 2**63 - 1:
            raise ValueError('Existing activation timestamp prevents generation')
        salt = os.urandom(16)
        kdf = Scrypt(salt = salt, length = 32, n = 2**17, r = 8, p = 1)
        cipher = Fernet(base64.urlsafe_b64encode(kdf.derive(passwordBytes)))
        data = {'localID': localID, 'generationTime_ns': timestamp,
                'scrypt_n': 2**17, 'scrypt_r': 8, 'scrypt_p': 1,
                'salt_b64': base64.b64encode(salt).decode('ascii'),
                'api_key_encrypted': cipher.encrypt(apiKey.encode('ascii')).decode('ascii'),
                'secret_key_encrypted': cipher.encrypt(secretKey.encode('ascii')).decode('ascii')}
        descriptor, temporaryName = tempfile.mkstemp(prefix = '.aaf-', suffix = '.tmp', dir = directory)
        temporaryPath = Path(temporaryName)
        with os.fdopen(descriptor, 'w', encoding = 'utf-8') as stream:
            json.dump(data, stream, indent = 4)
            stream.flush()
            os.fsync(stream.fileno())
        currentInfo = _checkedStat(directory, directory = True)
        if (directoryInfo.st_dev, directoryInfo.st_ino) != (currentInfo.st_dev, currentInfo.st_ino):
            raise ValueError('Unsafe activation file location')
        # Recheck after encryption and staging, before publishing a complete file.
        currentRecords, currentNames = _scanAAF(directory, localID)
        if len(currentNames) >= _MAX_ENTRIES:
            raise ValueError('Activation directory exceeds generation entry limit')
        if any(stamp >= timestamp for stamp, _ in currentRecords):
            raise ValueError('Activation files changed during generation')
        occupiedNames = {os.path.normcase(name) for name in currentNames}
        for index in range(_MAX_ENTRIES):
            name = f'{localID}.aaf' if index == 0 else f'{localID}_{index - 1}.aaf'
            if os.path.normcase(name) in occupiedNames:
                continue
            destination = directory / name
            try:
                if os.name == 'nt':
                    os.rename(temporaryPath, destination)
                    temporaryPath = None
                else:
                    os.link(temporaryPath, destination)
            except FileExistsError:
                raise ValueError('Activation files changed during generation') from None
            return destination
        raise ValueError('No activation filename available')
    except ValueError:
        raise
    except Exception:
        raise ValueError('Unable to generate local activation file') from None
    finally:
        if temporaryPath is not None:
            try:
                temporaryPath.unlink(missing_ok = True)
            except OSError:
                raise ValueError('Unable to remove activation staging file') from None


def decryptAAF(data, password):
    """Decrypt validated IPC parameters using the GUI's Scrypt/Fernet profile."""
    data = _payload(data)
    if not isinstance(password, str) or not password or len(password) > 4096:
        raise ValueError('Invalid activation password')
    try:
        parameters = data['encryption']
        kdf = Scrypt(salt = base64.b64decode(parameters['salt_b64']), length = 32,
                     n = parameters['scrypt_n'], r = parameters['scrypt_r'], p = parameters['scrypt_p'])
        cipher = Fernet(base64.urlsafe_b64encode(kdf.derive(password.encode('utf-8'))))
        return tuple(cipher.decrypt(data[key].encode('ascii')).decode('utf-8') for key in ('apiKey', 'secretKey'))
    except Exception:
        raise ValueError('Unable to decrypt activation file') from None
