"""Bounded project-local activation-file loading and GUI-compatible decryption."""
import base64
import json
import os
from pathlib import Path
import stat

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


_MAX_BYTES = 16384
_MAX_ENTRIES = 1024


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


def readAAF(pathProject, localID):
    """Return the latest exact-ID AAF as activation IPC parameters, or raise ValueError."""
    if not isinstance(localID, str) or not localID or len(localID) > 100:
        raise ValueError('Invalid account identifier')
    try:
        project = Path(os.path.abspath(os.fspath(pathProject)))
        for parent in reversed((project,) + tuple(project.parents)):
            _checkedStat(parent, directory = True)
        directory = project / 'sys' / 'data'
        _checkedStat(project / 'sys', directory = True)
        _checkedStat(directory, directory = True)
        records = []
        with os.scandir(directory) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_ENTRIES:
                    raise ValueError('Activation directory exceeds entry limit')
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
        if not records:
            raise ValueError('No local activation file found')
        latest = max(timestamp for timestamp, _ in records)
        candidates = [payload for timestamp, payload in records if timestamp == latest]
        if len(candidates) != 1:
            raise ValueError('Ambiguous activation files')
        return candidates[0]
    except (OSError, TypeError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError('Unable to read local activation file') from None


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
