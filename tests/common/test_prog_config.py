import io
import json
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest import mock

from common import program_config


class ProgramConfigTests(unittest.TestCase):
    def setUp(self):
        #All configuration contents stay in memory; no project or temp files.
        self.project = Path('in-memory-project')
        self.root = self.project / 'sys' / 'configs'
        self.commonPath = self.root / 'common' / 'prog.config'
        self.files = {}
        self.readPaths = []
        self.writePaths = []
        def openConfig(path, mode='r', encoding=None):
            self.assertEqual(mode, 'r')
            self.readPaths.append(path)
            if path not in self.files:
                raise FileNotFoundError(path)
            return io.StringIO(self.files[path])
        def writeConfig(path, config):
            self.writePaths.append(path)
            self.files[path] = json.dumps(config)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(Path, 'open', openConfig))
        stack.enter_context(mock.patch.object(program_config, '_writeConfig', writeConfig))
        stack.enter_context(mock.patch.object(program_config, '_configLock', nullcontext))

    def testFourProgramsShareOneGeneratedKeyAndFiveConfigPaths(self):
        expectedPaths = {self.commonPath}
        programs = ('live-core', 'live-gui', 'research-core', 'research-gui')
        results = {}
        for programID in programs:
            profile, role = programID.split('-')
            localPath = self.root / profile / role / 'prog.config'
            expectedPaths.add(localPath)
            result = program_config.loadProgramConfig(self.project, programID)
            config = result['IPC']
            self.assertTrue(config['enabled'])
            self.assertEqual(config['programID'], programID)
            self.assertEqual(config['host'], '127.0.0.1')
            self.assertEqual(set(config['peers']), set(programs) - {programID})
            self.assertEqual(result['SACInterval_s'], 0.2)
            self.assertNotIn('authKey', json.loads(self.files[localPath])['IPC'])
            results[programID] = config
        generated = json.loads(self.files[self.commonPath])['IPC']['authKey']
        self.assertGreaterEqual(len(generated.encode('utf-8')), 32)
        self.assertEqual(len({cfg['port'] for cfg in results.values()}), 4)
        for cfg in results.values():
            self.assertEqual(cfg['authKey'], generated)
            for peerID, peer in cfg['peers'].items():
                self.assertEqual(peer, {name: results[peerID][name] for name in ('host', 'port')})
        self.assertEqual(set(self.readPaths), expectedPaths)
        self.assertCountEqual(self.writePaths, expectedPaths)
        self.writePaths.clear()
        for programID in programs:
            self.assertEqual(program_config.loadProgramConfig(self.project, programID)['IPC'], results[programID])
        self.assertEqual(self.writePaths, [])

    def testOldJsonAndUnknownFieldsSurviveNormalization(self):
        localPath = self.root / 'live' / 'gui' / 'prog.config'
        self.files[self.commonPath] = json.dumps({'other': 9, 'IPC': {'extra': {'keep': 1}}})
        self.files[localPath] = json.dumps({'SACMaxAttempts': 7, 'SACInterval_s': -1,
                                           'nAnalyzers': 4, 'nSimulators': 'bad', 'custom': [1, 2]})
        result = program_config.loadProgramConfig(self.project, 'live-gui')
        self.assertEqual(result['SACMaxAttempts'], 7)
        self.assertEqual(result['SACInterval_s'], 0.1)
        self.assertEqual(result['nAnalyzers'], 4)
        self.assertEqual(result['nSimulators'], 1)
        self.assertEqual(result['custom'], [1, 2])
        self.assertEqual(json.loads(self.files[localPath])['custom'], [1, 2])
        saved = json.loads(self.files[self.commonPath])
        self.assertEqual(saved['other'], 9)
        self.assertEqual(saved['IPC']['extra'], {'keep': 1})

    def testNestedIPCOverridesAndKeyRotation(self):
        localPath = self.root / 'research' / 'gui' / 'prog.config'
        peer = {'host': 'localhost', 'port': 50021, 'custom': {'enabled': 'future'}}
        localIPC = {'enabled': False, 'port': 50022, 'peers': {'live-gui': peer},
                    'custom': {'a': [True]}, 'requestTimeout_s': 7}
        self.files[localPath] = json.dumps({'other': 'keep', 'IPC': localIPC})
        self.files[self.commonPath] = json.dumps({'IPC': {'authKey': 'a' * 32}})
        result = program_config.loadProgramConfig(self.project, 'research-gui')
        saved = json.loads(self.files[localPath])
        self.assertEqual(saved['other'], 'keep')
        for name, value in localIPC.items():
            self.assertEqual(saved['IPC'][name], value)
            self.assertEqual(result['IPC'][name], value)
        self.assertEqual(result['IPC']['authKey'], 'a' * 32)
        self.files[self.commonPath] = json.dumps({'IPC': {'authKey': 'b' * 32}})
        self.assertEqual(program_config.loadProgramConfig(self.project, 'research-gui')['IPC']['authKey'], 'b' * 32)
        saved['IPC'].update(authKey='c' * 32, peers={})
        self.files[localPath] = json.dumps(saved)
        result = program_config.loadProgramConfig(self.project, 'research-gui')
        self.assertEqual(result['IPC']['authKey'], 'c' * 32)
        self.assertEqual(result['IPC']['peers'], {})

    def testRejectInvalidValuesBeforeSaving(self):
        localPath = self.root / 'live' / 'core' / 'prog.config'
        invalid = [
            {'enabled': 1}, {'programID': 'research-core'}, {'host': '0.0.0.0'},
            {'port': 0}, {'port': 65536}, {'port': True}, {'authKey': 'short-key'},
            {'connectTimeout_s': 0}, {'requestTimeout_s': float('nan')},
            {'reconnectInterval_s': -0.5}, {'maxMessageBytes': 0}, {'maxMessageBytes': 2**32},
            {'peers': []}, {'peers': {'live-core': {'host': '127.0.0.1', 'port': 1}}},
            {'peers': {'research-core': {'host': 'example.invalid', 'port': 1}}},
            {'peers': {'research-gui': {'host': '127.0.0.1', 'port': -1}}},
        ]
        for overrides in invalid:
            with self.subTest(field=next(iter(overrides))):
                text = json.dumps({'IPC': overrides})
                self.files[localPath] = text
                with self.assertRaises(ValueError) as caught:
                    program_config.loadProgramConfig(self.project, 'live-core')
                self.assertNotIn('short-key', str(caught.exception))
                self.assertEqual(self.writePaths, [])
                self.assertEqual(self.files[localPath], text)
