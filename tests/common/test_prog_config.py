import io
import json
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest import mock

from common import program_config


CORE_DEFAULTS = {'CLI': {'historySize': 100, 'autoComplete': True, 'showCriticalErrors': True},
                 'Logging': {'level': 'INFO', 'maxFileSize_MB': 100, 'retentionDays': 7,
                             'traceRetentionDays': 1, 'abnormalRetentionDays': 90, 'maxTotalLogs_GB': 20,
                             'queueSize': 10000, 'flushInterval_s': 1.0},
                 'LogViewer': {'initialLines': 200, 'refreshInterval_ms': 100}}
NNA_BATCH_SETTINGS_DEFAULTS = {'IMMEDIATE': {}, 'FIXED': {'period_ms': 100},
                               'EXTENSIVE': {'idle_ms': 10, 'maxWait_ms': 100},
                               'DYNAMIC': {'queueWindow': 32, 'batchWindow': 8,
                                           'batchWeight': 10, 'maxWait_ms': 100}}
LIVE_BATCH_DEFAULTS = {'nnaBatchMode': 'IMMEDIATE', 'nnaBatchSettings': NNA_BATCH_SETTINGS_DEFAULTS}


class ProgramConfigTests(unittest.TestCase):
    def setUp(self):
        #All configuration contents stay in memory; no project or temp files.
        self.project = Path('in-memory-project')
        self.commonPath = self.project / 'sys' / 'configs' / 'common' / 'system.config'
        self.legacyPath = self.commonPath.with_name('prog.config')
        self.programs = ('live-core', 'live-gui', 'research-core', 'research-gui')
        self.rolePaths = {programID: self.project.joinpath('sys', 'configs', *programID.split('-'), 'system.config')
                          for programID in self.programs}
        self.defaultPorts = dict(zip(self.programs, (48100, 48101, 48102, 48103)))
        self.files = {}
        self.readPaths = []
        self.writePaths = []
        self.removedPaths = []
        def openConfig(path, mode = 'r', encoding = None):
            self.assertEqual(mode, 'r')
            self.readPaths.append(path)
            if path not in self.files:
                raise FileNotFoundError(path)
            return io.StringIO(self.files[path])
        def writeConfig(path, config):
            self.writePaths.append(path)
            self.files[path] = json.dumps(config)
        def unlinkConfig(path, missing_ok = False):
            self.removedPaths.append(path)
            if path not in self.files and not missing_ok:
                raise FileNotFoundError(path)
            self.files.pop(path, None)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(Path, 'open', openConfig))
        stack.enter_context(mock.patch.object(Path, 'exists', lambda path: path in self.files))
        stack.enter_context(mock.patch.object(Path, 'unlink', unlinkConfig))
        stack.enter_context(mock.patch.object(program_config, '_writeConfig', writeConfig))
        stack.enter_context(mock.patch.object(program_config, '_configLock', nullcontext))

    def testFourProgramsShareKeyAndCreateIndependentSystemFiles(self):
        results = {programID: program_config.loadProgramConfig(self.project, programID)
                   for programID in self.programs}
        saved = json.loads(self.files[self.commonPath])
        sharedIPC = saved['IPC']
        self.assertEqual(sharedIPC['ports'], self.defaultPorts)
        self.assertGreaterEqual(len(sharedIPC['authKey'].encode('utf-8')), 32)
        self.assertEqual(sharedIPC['prdResyncInterval_s'], 5.0)
        self.assertNotIn('enabled', sharedIPC)
        self.assertEqual(self.writePaths, list(self.rolePaths.values()) + [self.commonPath])
        self.assertEqual(set(self.readPaths), {self.commonPath, *self.rolePaths.values()})
        self.assertEqual(set(self.files), {self.commonPath, *self.rolePaths.values()})
        self.assertNotIn('nAnalyzers', saved)
        self.assertEqual(json.loads(self.files[self.rolePaths['live-core']]), {'nAnalyzers': 1, **LIVE_BATCH_DEFAULTS, **CORE_DEFAULTS})
        for programID in self.programs[1:]:
            expected = CORE_DEFAULTS if programID == 'research-core' else {}
            self.assertEqual(json.loads(self.files[self.rolePaths[programID]]), expected)
        for programID, result in results.items():
            config = result['IPC']
            self.assertNotIn('enabled', config)
            self.assertEqual(config['programID'], programID)
            self.assertEqual(config['host'], '127.0.0.1')
            self.assertEqual(config['port'], self.defaultPorts[programID])
            self.assertEqual(config['authKey'], sharedIPC['authKey'])
            self.assertEqual(result['SACInterval_s'], 0.2)
            self.assertEqual(result['nAnalyzers'], 1)
            self.assertEqual(result['nSimulators'], 1)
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
        self.files[self.legacyPath] = json.dumps(original)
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
        self.assertNotIn('nAnalyzers', saved)
        self.assertEqual(json.loads(self.files[self.rolePaths['live-core']]), {'nAnalyzers': 4, **LIVE_BATCH_DEFAULTS, **CORE_DEFAULTS})
        self.assertNotIn(self.legacyPath, self.files)
        self.assertEqual(self.removedPaths, [self.legacyPath])

    def testLegacyEnabledFalseIsRemovedFromSavedAndRuntimeConfiguration(self):
        self.files[self.commonPath] = json.dumps({'IPC': {'enabled': False, 'authKey': 'a' * 32}})
        result = program_config.loadProgramConfig(self.project, 'live-gui')
        saved = json.loads(self.files[self.commonPath])
        self.assertNotIn('enabled', result['IPC'])
        self.assertNotIn('enabled', saved['IPC'])

    def testMigrationPreservesNewRoleSettingsAndExistingSharedKey(self):
        legacy = {'nAnalyzers': 4, 'custom': {'legacy': True, 'priority': 'old'},
                  'IPC': {'authKey': 'a' * 32, 'extra': {'legacy': True}}}
        common = {'custom': {'priority': 'new'}, 'IPC': {'authKey': 'b' * 32}}
        live = {'nAnalyzers': 9, 'futureSetting': {'keep': [1, 2]}}
        gui = {'futureSetting': {'keep': True}}
        self.files[self.legacyPath] = json.dumps(legacy)
        self.files[self.commonPath] = json.dumps(common)
        self.files[self.rolePaths['live-core']] = json.dumps(live)
        self.files[self.rolePaths['live-gui']] = json.dumps(gui)
        with mock.patch.object(program_config.secrets, 'token_hex') as generate:
            result = program_config.loadProgramConfig(self.project, 'live-gui')
        generate.assert_not_called()
        self.assertEqual(result['nAnalyzers'], 9)
        self.assertEqual(result['IPC']['authKey'], 'b' * 32)
        self.assertEqual(result['IPC']['extra'], {'legacy': True})
        self.assertEqual(result['custom'], {'legacy': True, 'priority': 'new'})
        self.assertEqual(json.loads(self.files[self.rolePaths['live-core']]), {**live, **LIVE_BATCH_DEFAULTS, **CORE_DEFAULTS})
        self.assertEqual(json.loads(self.files[self.rolePaths['live-gui']]), gui)
        self.assertIn(self.rolePaths['live-core'], self.writePaths)
        self.assertNotIn(self.rolePaths['live-gui'], self.writePaths)
        self.assertEqual(self.writePaths[-1], self.commonPath)
        self.assertNotIn(self.legacyPath, self.files)

    def testRoleEndpointsRemainOnDiskButCannotOverrideSharedEndpoints(self):
        self.files[self.commonPath] = json.dumps({'IPC': {'authKey': 'a' * 32},
                                                 'marketDB': {'host': 'localhost', 'port': 14567}})
        role = {'IPC': {'host': '0.0.0.0', 'authKey': 'invalid'},
                'marketDB': {'host': 'outside', 'port': 80}, 'custom': True}
        rolePath = self.rolePaths['research-core']
        self.files[rolePath] = json.dumps(role)
        result = program_config.loadProgramConfig(self.project, 'research-core')
        self.assertEqual(result['IPC']['host'], '127.0.0.1')
        self.assertEqual(result['IPC']['authKey'], 'a' * 32)
        self.assertEqual(result['marketDB'], {'host': 'localhost', 'port': 14567})
        self.assertTrue(result['custom'])
        self.assertEqual(json.loads(self.files[rolePath]), {**role, **CORE_DEFAULTS})
        self.assertIn(rolePath, self.writePaths)

    def testFailedCommonCommitKeepsLegacyAndRetryPreservesMigratedCount(self):
        legacy = {'nAnalyzers': 7, 'IPC': {'authKey': 'a' * 32}, 'custom': [1, 2]}
        original = json.dumps(legacy)
        self.files[self.legacyPath] = original
        write = program_config._writeConfig
        def failCommon(path, config):
            if path == self.commonPath:
                raise OSError('commit failed')
            write(path, config)
        with mock.patch.object(program_config, '_writeConfig', failCommon):
            with self.assertRaisesRegex(OSError, 'commit failed'):
                program_config.loadProgramConfig(self.project, 'live-core')
        self.assertEqual(self.files[self.legacyPath], original)
        self.assertNotIn(self.commonPath, self.files)
        self.assertEqual(self.removedPaths, [])
        self.assertEqual(json.loads(self.files[self.rolePaths['live-core']]), {'nAnalyzers': 7, **LIVE_BATCH_DEFAULTS, **CORE_DEFAULTS})
        result = program_config.loadProgramConfig(self.project, 'live-core')
        self.assertEqual(result['nAnalyzers'], 7)
        self.assertEqual(result['IPC']['authKey'], 'a' * 32)
        self.assertEqual(result['custom'], [1, 2])
        self.assertNotIn(self.legacyPath, self.files)
        self.writePaths.clear()
        program_config.loadProgramConfig(self.project, 'live-core')
        self.assertEqual(self.writePaths, [])

    def testLoadedAnalyzerCountClampsAndPersistsIntegerInLiveCoreOnly(self):
        livePath = self.rolePaths['live-core']
        for count, expected in ((99, 20), (-4, 1), (True, 1), (1.0, 1), ('4', 1)):
            with self.subTest(count = count):
                self.files[livePath] = json.dumps({'nAnalyzers': count, 'keep': True})
                for programID in self.programs:
                    result = program_config.loadProgramConfig(self.project, programID)
                    self.assertIs(type(result['nAnalyzers']), int)
                    self.assertEqual(result['nAnalyzers'], expected)
                    self.assertIn('nSimulators', result)
                saved = json.loads(self.files[livePath])
                self.assertIs(type(saved['nAnalyzers']), int)
                self.assertEqual(saved, {'nAnalyzers': expected, 'keep': True, **LIVE_BATCH_DEFAULTS, **CORE_DEFAULTS})
                self.assertNotIn('nAnalyzers', json.loads(self.files[self.commonPath]))
                for programID in self.programs[1:]:
                    self.assertNotIn('nAnalyzers', json.loads(self.files[self.rolePaths[programID]]))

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
        self.assertEqual(set(self.readPaths), {self.commonPath, *self.rolePaths.values()})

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

    def testCoreDefaultsPreserveRoleValuesAndUnknownFields(self):
        rolePath = self.rolePaths['research-core']
        original = {'CLI': {'historySize': 250, 'custom': 'keep'},
                    'Logging': {'level': 'DEBUG', 'retentionDays': 90, 'future': True},
                    'LogViewer': {'initialLines': 400, 'custom': [1, 2]},
                    'nSimulators': 3}
        self.files[rolePath] = json.dumps(original)
        result = program_config.loadProgramConfig(self.project, 'research-core')
        saved = json.loads(self.files[rolePath])
        self.assertEqual(saved['CLI'], {**CORE_DEFAULTS['CLI'], **original['CLI']})
        self.assertEqual(saved['Logging'], {**CORE_DEFAULTS['Logging'], **original['Logging']})
        self.assertEqual(saved['LogViewer'], {**CORE_DEFAULTS['LogViewer'], **original['LogViewer']})
        self.assertEqual(saved['nSimulators'], 3)
        self.assertEqual(result['CLI'], saved['CLI'])
        self.writePaths.clear()
        program_config.loadProgramConfig(self.project, 'research-core')
        self.assertEqual(self.writePaths, [])

    def testInvalidCoreRoleSettingsFailBeforeAnyWrite(self):
        invalidRoles = (
            {'CLI': {'historySize': True}}, {'CLI': {'autoComplete': 1}},
            {'CLI': {'showCriticalErrors': 'true'}},
            {'Logging': {'level': 'VERBOSE'}}, {'Logging': {'maxFileSize_MB': 0}},
            {'Logging': {'maxFileSize_MB': float('inf')}},
            {'Logging': {'retentionDays': 0}}, {'Logging': {'queueSize': 1.5}},
            {'Logging': {'flushInterval_s': float('nan')}},
            {'LogViewer': {'initialLines': 5001}}, {'LogViewer': {'refreshInterval_ms': 19}},
        )
        rolePath = self.rolePaths['live-core']
        for role in invalidRoles:
            with self.subTest(role = role):
                original = json.dumps(role)
                self.files[rolePath] = original
                with self.assertRaises(ValueError):
                    program_config.loadProgramConfig(self.project, 'live-core')
                self.assertEqual(self.writePaths, [])
                self.assertEqual(self.files, {rolePath: original})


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
        livePath = self.rolePaths['live-core']
        self.files[livePath] = json.dumps(original)
        program_config.saveAnalyzerCount(self.project, 20)
        expected = dict(original, nAnalyzers = 20)
        self.assertEqual(json.loads(self.files[livePath]), expected)
        self.assertEqual(self.writePaths, [livePath])
        program_config.saveAnalyzerCount(self.project, 20)
        self.assertEqual(self.writePaths, [livePath])
        self.assertEqual(set(self.readPaths), {livePath})
        for count in (True, 0, 21, '2', 2.0):
            with self.assertRaises(ValueError):
                program_config.saveAnalyzerCount(self.project, count)
        self.assertEqual(json.loads(self.files[livePath]), expected)

    def testInferenceBatchPeriodDefaultsAndPersistsOnlyInLiveCore(self):
        livePath = self.rolePaths['live-core']
        for period in (0, 25.5, 100):
            with self.subTest(period = period):
                self.files[livePath] = json.dumps({'nnaBatchPeriod_ms': period, 'keep': True})
                loaded = program_config.loadProgramConfig(self.project, 'live-core')
                self.assertEqual(loaded['nnaBatchPeriod_ms'], period)
                saved = json.loads(self.files[livePath])
                self.assertNotIn('nnaBatchPeriod_ms', saved)
                self.assertEqual(saved['nnaBatchSettings']['FIXED']['period_ms'], period)
                self.assertTrue(json.loads(self.files[livePath])['keep'])
                for programID in self.programs[1:]:
                    self.assertNotIn('nnaBatchPeriod_ms', json.loads(self.files[self.rolePaths[programID]]))
        normalized = program_config.normalizeProgramConfig({}, 'live-core', 'a' * 32)
        self.assertEqual(normalized['nnaBatchPeriod_ms'], 100)
        self.assertEqual(normalized['nnaBatchMode'], 'IMMEDIATE')
        self.assertEqual(normalized['nnaBatchSettings'], NNA_BATCH_SETTINGS_DEFAULTS)

    def testInferenceBatchModeAndAllModeSettingsArePreserved(self):
        livePath = self.rolePaths['live-core']
        settings = {'IMMEDIATE': {}, 'FIXED': {'period_ms': 42},
                    'EXTENSIVE': {'idle_ms': 7, 'maxWait_ms': 80},
                    'DYNAMIC': {'queueWindow': 16, 'batchWindow': 4, 'batchWeight': 5, 'maxWait_ms': 90}}
        self.files[livePath] = json.dumps({'nnaBatchMode': 'DYNAMIC', 'nnaBatchSettings': settings, 'keep': True})
        loaded = program_config.loadProgramConfig(self.project, 'live-core')
        saved = json.loads(self.files[livePath])
        self.assertEqual(loaded['nnaBatchMode'], 'DYNAMIC')
        self.assertEqual(loaded['nnaBatchSettings'], settings)
        self.assertEqual(saved['nnaBatchSettings'], settings)
        self.assertEqual(saved['nnaBatchMode'], 'DYNAMIC')
        self.assertEqual(loaded['nnaBatchPeriod_ms'], 42)
        self.assertTrue(saved['keep'])
        for mode in ('IMMEDIATE', 'FIXED', 'EXTENSIVE', 'DYNAMIC'):
            self.files[livePath] = json.dumps({'nnaBatchMode': mode})
            self.assertEqual(program_config.loadProgramConfig(self.project, 'live-core')['nnaBatchMode'], mode)

    def testLegacyAdaptiveAndQueueModesMigrateToCanonicalNames(self):
        livePath = self.rolePaths['live-core']
        legacySettings = {'FIXED': {'period_ms': 75},
                          'ADAPTIVE': {'idle_ms': 6, 'maxWait_ms': 90},
                          'QUEUE': {'queueWindow': 20, 'batchWindow': 5,
                                    'batchWeight': 7, 'maxWait_ms': 95}}
        for oldMode, newMode, oldSettings, newSettings in (
                ('ADAPTIVE', 'EXTENSIVE', 'ADAPTIVE', 'EXTENSIVE'),
                ('QUEUE', 'DYNAMIC', 'QUEUE', 'DYNAMIC')):
            with self.subTest(oldMode=oldMode):
                self.files[livePath] = json.dumps({'nnaBatchMode': oldMode, 'nnaBatchSettings': legacySettings})
                loaded = program_config.loadProgramConfig(self.project, 'live-core')
                saved = json.loads(self.files[livePath])
                self.assertEqual(loaded['nnaBatchMode'], newMode)
                self.assertEqual(saved['nnaBatchMode'], newMode)
                self.assertNotIn(oldSettings, saved['nnaBatchSettings'])
                self.assertEqual(saved['nnaBatchSettings'][newSettings], legacySettings[oldSettings])
                self.assertEqual(saved['nnaBatchSettings']['FIXED']['period_ms'], 75)

        self.files[livePath] = json.dumps({'nnaBatchPeriod_ms': 63})
        loaded = program_config.loadProgramConfig(self.project, 'live-core')
        saved = json.loads(self.files[livePath])
        self.assertEqual(loaded['nnaBatchMode'], 'FIXED')
        self.assertEqual(saved['nnaBatchSettings']['FIXED']['period_ms'], 63)
        self.assertNotIn('nnaBatchPeriod_ms', saved)

    def testInvalidInferenceBatchModesAndSettingsFailBeforeWriting(self):
        livePath = self.rolePaths['live-core']
        for config, expected in (({'nnaBatchMode': 'UNKNOWN'}, 'nnaBatchMode'),
                                 ({'nnaBatchMode': None}, 'nnaBatchMode'),
                                 ({'nnaBatchSettings': {'EXTENSIVE': {'idle_ms': 101}}}, 'EXTENSIVE'),
                                 ({'nnaBatchSettings': {'DYNAMIC': {'queueWindow': 0}}}, 'queueWindow'),
                                 ({'nnaBatchSettings': None}, 'nnaBatchSettings'),
                                 ({'nnaBatchSettings': {'EXTENSIVE': {'idle_ms': 10, 'maxWait_ms': 100,
                                                                      'unrecognized': 1}}},
                                  'nnaBatchSettings.EXTENSIVE.unrecognized'),
                                 ({'nnaBatchSettings': {'DYNAMIC': {'maxsize': 256}}},
                                  'nnaBatchSettings.DYNAMIC.maxsize'),
                                 ({'nnaBatchPeriod_ms': None}, 'nnaBatchPeriod_ms')):
            with self.subTest(config=config):
                self.files[livePath] = json.dumps(config)
                with self.assertRaisesRegex(ValueError, expected):
                    program_config.loadProgramConfig(self.project, 'live-core')
                with self.assertRaisesRegex(ValueError, expected):
                    program_config.normalizeProgramConfig(config, 'live-core', 'a' * 32)
                self.assertEqual(self.writePaths, [])

    def testInvalidInferenceBatchPeriodFailsBeforeWriting(self):
        livePath = self.rolePaths['live-core']
        for period in (-1, True, '100', None, float('nan'), float('inf')):
            with self.subTest(period = period):
                self.files[livePath] = json.dumps({'nnaBatchPeriod_ms': period})
                with self.assertRaisesRegex(ValueError, 'nnaBatchPeriod_ms'):
                    program_config.loadProgramConfig(self.project, 'live-core')
                with self.assertRaisesRegex(ValueError, 'nnaBatchPeriod_ms'):
                    program_config.normalizeProgramConfig({'nnaBatchPeriod_ms': period}, 'live-core', 'a' * 32)
                self.assertEqual(self.writePaths, [])
