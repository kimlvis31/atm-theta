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
        self.commonPath = self.project / 'sys' / 'configs' / 'common' / 'prog.config'
        self.programs = ('live-core', 'live-gui', 'research-core', 'research-gui')
        self.defaultPorts = dict(zip(self.programs, (48100, 48101, 48102, 48103)))
        self.files = {}
        self.readPaths = []
        self.writePaths = []
        def openConfig(path, mode = 'r', encoding = None):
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

    def testFourProgramsUseOnlyOneSharedConfigAndGeneratedKey(self):
        results = {programID: program_config.loadProgramConfig(self.project, programID)
                   for programID in self.programs}
        saved = json.loads(self.files[self.commonPath])
        sharedIPC = saved['IPC']
        self.assertEqual(sharedIPC['ports'], self.defaultPorts)
        self.assertGreaterEqual(len(sharedIPC['authKey'].encode('utf-8')), 32)
        self.assertEqual(sharedIPC['prdResyncInterval_s'], 5.0)
        self.assertNotIn('enabled', sharedIPC)
        self.assertEqual(self.writePaths, [self.commonPath])
        self.assertEqual(set(self.readPaths), {self.commonPath})
        self.assertEqual(set(self.files), {self.commonPath})
        for programID, result in results.items():
            config = result['IPC']
            self.assertNotIn('enabled', config)
            self.assertEqual(config['programID'], programID)
            self.assertEqual(config['host'], '127.0.0.1')
            self.assertEqual(config['port'], self.defaultPorts[programID])
            self.assertEqual(config['authKey'], sharedIPC['authKey'])
            self.assertEqual(result['SACInterval_s'], 0.2)
            self.assertEqual(config['peers'],
                             {peerID: {'host': '127.0.0.1', 'port': port}
                              for peerID, port in self.defaultPorts.items() if peerID != programID})
        for field in ('programID', 'port', 'peers'):
            self.assertNotIn(field, sharedIPC)
        self.writePaths.clear()
        for programID in self.programs:
            self.assertEqual(program_config.loadProgramConfig(self.project, programID), results[programID])
        self.assertEqual(self.writePaths, [])

    def testSharedLegacyApplicationValuesAndUnknownFieldsArePreserved(self):
        original = {'SACMaxAttempts': 7, 'SACInterval_s': -1, 'nAnalyzers': 4,
                    'nSimulators': 'bad', 'custom': [1, 2],
                    'IPC': {'extra': {'keep': [1, {'future': True}]}}}
        self.files[self.commonPath] = json.dumps(original)
        result = program_config.loadProgramConfig(self.project, 'live-gui')
        self.assertEqual(result['SACMaxAttempts'], 7)
        self.assertEqual(result['SACInterval_s'], 0.1)
        self.assertEqual(result['nAnalyzers'], 4)
        self.assertEqual(result['nSimulators'], 1)
        self.assertEqual(result['custom'], [1, 2])
        saved = json.loads(self.files[self.commonPath])
        self.assertEqual(saved['custom'], original['custom'])
        self.assertEqual(saved['IPC']['extra'], original['IPC']['extra'])
        self.assertEqual(result['IPC']['extra'], original['IPC']['extra'])
        self.assertEqual(set(self.readPaths + self.writePaths), {self.commonPath})

    def testLegacyEnabledFalseIsRemovedFromSavedAndRuntimeConfiguration(self):
        self.files[self.commonPath] = json.dumps({'IPC': {'enabled': False, 'authKey': 'a' * 32}})
        result = program_config.loadProgramConfig(self.project, 'live-gui')
        saved = json.loads(self.files[self.commonPath])
        self.assertNotIn('enabled', result['IPC'])
        self.assertNotIn('enabled', saved['IPC'])

    def testSharedSocketOverridesAndKeyRotationApplyToEveryProgram(self):
        sharedIPC = {'host': 'localhost', 'ports': self.defaultPorts,
                     'authKey': 'a' * 32, 'requestTimeout_s': 7,
                     'prdResyncInterval_s': 0.5, 'custom': {'nested': [True]}}
        self.files[self.commonPath] = json.dumps({'other': 'keep', 'IPC': sharedIPC})
        for programID in self.programs:
            result = program_config.loadProgramConfig(self.project, programID)
            self.assertNotIn('enabled', result['IPC'])
            for field in ('host', 'authKey', 'requestTimeout_s', 'prdResyncInterval_s', 'custom'):
                self.assertEqual(result['IPC'][field], sharedIPC[field])
            self.assertEqual(result['other'], 'keep')
            for peer in result['IPC']['peers'].values():
                self.assertEqual(peer['host'], 'localhost')
        saved = json.loads(self.files[self.commonPath])
        for field, value in sharedIPC.items():
            self.assertEqual(saved['IPC'][field], value)
        saved['IPC']['authKey'] = 'b' * 32
        self.files[self.commonPath] = json.dumps(saved)
        for programID in self.programs:
            self.assertEqual(program_config.loadProgramConfig(self.project, programID)['IPC']['authKey'], 'b' * 32)

    def testSharedPortChangeUpdatesOwnEndpointAndEveryPeerRoute(self):
        program_config.loadProgramConfig(self.project, 'live-core')
        saved = json.loads(self.files[self.commonPath])
        saved['IPC']['ports']['research-gui'] = 50333
        self.files[self.commonPath] = json.dumps(saved)
        self.writePaths.clear()
        for programID in self.programs:
            config = program_config.loadProgramConfig(self.project, programID)['IPC']
            if programID == 'research-gui':
                self.assertEqual(config['port'], 50333)
            else:
                self.assertEqual(config['peers']['research-gui'], {'host': '127.0.0.1', 'port': 50333})
        self.assertEqual(self.writePaths, [])
        self.assertEqual(set(self.readPaths), {self.commonPath})

    def testInvalidSharedSocketValuesFailWithoutWriting(self):
        invalid = (
            {'host': '0.0.0.0'}, {'authKey': 'short-key'},
            {'connectTimeout_s': 0}, {'requestTimeout_s': float('nan')},
            {'reconnectInterval_s': -0.5}, {'prdResyncInterval_s': 0},
            {'prdResyncInterval_s': float('nan')}, {'maxMessageBytes': 0},
            {'maxMessageBytes': 2 ** 32},
        )
        for overrides in invalid:
            with self.subTest(overrides = overrides):
                original = json.dumps({'IPC': overrides})
                self.files[self.commonPath] = original
                with self.assertRaises(ValueError) as caught:
                    program_config.loadProgramConfig(self.project, 'live-core')
                self.assertNotIn('short-key', str(caught.exception))
                self.assertEqual(self.writePaths, [])
                self.assertEqual(self.files, {self.commonPath: original})

    def testInvalidSharedPortMapsFailBeforeAnyWrite(self):
        incomplete = self.defaultPorts.copy()
        del incomplete['research-gui']
        extra = {**self.defaultPorts, 'unknown': 50333}
        duplicate = {**self.defaultPorts, 'research-core': 48100}
        invalidMaps = [[], {}, incomplete, extra, duplicate]
        for port in (0, 65536, True, '48102'):
            ports = self.defaultPorts.copy()
            ports['research-core'] = port
            invalidMaps.append(ports)
        for ports in invalidMaps:
            with self.subTest(ports = ports):
                original = json.dumps({'IPC': {'ports': ports}})
                self.files[self.commonPath] = original
                with self.assertRaises(ValueError):
                    program_config.loadProgramConfig(self.project, 'live-core')
                self.assertEqual(self.writePaths, [])
                self.assertEqual(self.files, {self.commonPath: original})

    def testMalformedSharedObjectsFailWithoutCreatingRoleConfigs(self):
        for document in ([], {'IPC': []}):
            with self.subTest(document = document):
                original = json.dumps(document)
                self.files[self.commonPath] = original
                with self.assertRaises(ValueError):
                    program_config.loadProgramConfig(self.project, 'live-core')
                self.assertEqual(self.writePaths, [])
                self.assertEqual(self.files, {self.commonPath: original})
                self.assertEqual(set(self.readPaths), {self.commonPath})


    def testLiveCoreAnalyzerCountIsClampedWithoutResearchCap(self):
        for count, expected in ((99, 20), (20, 20), (1, 1), (0, 1), (True, 1), ('4', 1)):
            with self.subTest(count = count):
                live = program_config.normalizeProgramConfig({'nAnalyzers': count}, 'live-core', 'a' * 32)
                self.assertEqual(live['nAnalyzers'], expected)
                self.assertIs(type(live['nAnalyzers']), int)
        research = program_config.normalizeProgramConfig({'nAnalyzers': 99}, 'research-core', 'a' * 32)
        self.assertEqual(research['nAnalyzers'], 99)

    def testSaveAnalyzerCountChangesOnlyOneFieldAndIsIdempotent(self):
        original = {'nAnalyzers': 4, 'other': {'untouched': [1, 2]}, 'IPC': {'authKey': 'a' * 32}}
        self.files[self.commonPath] = json.dumps(original)
        program_config.saveAnalyzerCount(self.project, 20)
        expected = dict(original, nAnalyzers = 20)
        self.assertEqual(json.loads(self.files[self.commonPath]), expected)
        self.assertEqual(self.writePaths, [self.commonPath])
        program_config.saveAnalyzerCount(self.project, 20)
        self.assertEqual(self.writePaths, [self.commonPath])
        self.assertEqual(set(self.readPaths), {self.commonPath})
        for count in (True, 0, 21, '2', 2.0):
            with self.assertRaises(ValueError):
                program_config.saveAnalyzerCount(self.project, count)
        self.assertEqual(json.loads(self.files[self.commonPath]), expected)
