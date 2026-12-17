import base64
import stat
import unittest
from types import SimpleNamespace
from unittest import mock

from cryptography.fernet import Fernet
from live.core.cli import aaf


class LiveAAFTests(unittest.TestCase):
    def payload(self):
        cipher = Fernet(Fernet.generate_key())
        return {'encryption': {'scrypt_n': 2**17, 'scrypt_r': 8, 'scrypt_p': 1,
                               'salt_b64': base64.b64encode(b'0123456789abcdef').decode()},
                'apiKey': cipher.encrypt(b'synthetic-api').decode(),
                'secretKey': cipher.encrypt(b'synthetic-secret').decode()}

    def record(self, timestamp = 1, localID = 'account'):
        payload = self.payload()
        payload['encryption']['salt_b64'] = base64.b64encode(b'0123456789abcdef').decode()
        return dict(payload['encryption'], localID = localID, generationTime_ns = timestamp,
                    api_key_encrypted = payload['apiKey'], secret_key_encrypted = payload['secretKey'])

    def read(self, records):
        entries = mock.MagicMock()
        entries.__enter__.return_value = iter(SimpleNamespace(name = name) for name in records)
        with mock.patch.object(aaf, '_checkedStat'), mock.patch.object(aaf.os, 'scandir', return_value = entries), \
                mock.patch.object(aaf, '_readLocalFile', side_effect = lambda path: records[path.name]):
            return aaf.readAAF('synthetic-project', 'account')

    def testLatestExactIDAndIPCShape(self):
        old, latest = self.record(1), self.record(2)
        result = self.read({'old.aaf': old, 'latest.AAF': latest, 'other.aaf': self.record(3, 'ACCOUNT')})
        self.assertEqual(set(result), {'encryption', 'apiKey', 'secretKey'})
        self.assertEqual(result['apiKey'], latest['api_key_encrypted'])

    def testAmbiguousTimestampAndMissingAccount(self):
        for records in ({'one.aaf': self.record(), 'two.aaf': self.record()},
                        {'other.aaf': self.record(localID = 'different')}):
            with self.assertRaises(ValueError):
                self.read(records)

    def testRejectsUnsafeKDFBeforeDeriving(self):
        for key, value in (('scrypt_n', 2**30), ('scrypt_r', True), ('scrypt_p', 0), ('salt_b64', 'invalid')):
            data = self.record()
            data[key] = value
            with mock.patch.object(aaf, 'Scrypt') as kdf, self.assertRaises(ValueError):
                self.read({'one.aaf': data})
            kdf.assert_not_called()

    def testSyntheticGUIEncryptionAndWrongPassword(self):
        salt = b'0123456789abcdef'
        key = aaf.Scrypt(salt = salt, length = 32, n = 2**17, r = 8, p = 1).derive(b'synthetic-password')
        cipher = Fernet(base64.urlsafe_b64encode(key))
        data = self.payload()
        data['encryption']['salt_b64'] = base64.b64encode(salt).decode()
        data['apiKey'] = cipher.encrypt(b'synthetic-api').decode()
        data['secretKey'] = cipher.encrypt(b'synthetic-secret').decode()
        self.assertEqual(aaf.decryptAAF(data, 'synthetic-password'), ('synthetic-api', 'synthetic-secret'))
        with self.assertRaisesRegex(ValueError, '^Unable to decrypt activation file$'):
            aaf.decryptAAF(data, 'wrong-password')

    def testBoundedReadAndDuplicateJSONKeys(self):
        info = SimpleNamespace(st_size = 2, st_dev = 1, st_ino = 2)
        stream = mock.MagicMock()
        stream.__enter__.return_value = stream
        for raw in (b'x' * (aaf._MAX_BYTES + 1), b'{"localID":"one","localID":"two"}'):
            stream.read.return_value = raw
            with mock.patch.object(aaf, '_checkedStat', return_value = info), \
                    mock.patch.object(aaf.os, 'fstat', return_value = info), \
                    mock.patch('builtins.open', return_value = stream), self.assertRaises(ValueError):
                aaf._readLocalFile('synthetic.aaf')
            stream.read.assert_called_with(aaf._MAX_BYTES + 1)

    def testRejectsSymlinksAndWindowsReparsePoints(self):
        for mode, attributes in ((stat.S_IFLNK, 0), (stat.S_IFREG, 0x400)):
            with mock.patch.object(aaf.os, 'lstat', return_value = SimpleNamespace(st_mode = mode, st_file_attributes = attributes)), \
                    self.assertRaises(ValueError):
                aaf._checkedStat('synthetic.aaf')

    def testRejectsTraversalEntryAndDirectoryLimit(self):
        with self.assertRaises(ValueError):
            self.read({'../outside.aaf': self.record()})
        with mock.patch.object(aaf, '_MAX_ENTRIES', 1), self.assertRaises(ValueError):
            self.read({'one.aaf': self.record(1), 'two.aaf': self.record(2)})
