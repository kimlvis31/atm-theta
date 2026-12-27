"""Offline dynamic live input bounds, descriptor transfers and memory budgets."""
import importlib.util
import io
import json
from pathlib import Path
import queue
import re
import threading
import types
import unittest
from unittest import mock

from live.core.cli.commands import LiveCommands
from live.core.cli.launch import readInput, validate


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('dynamic_market_inputs', ROOT / 'src/live/core/inspection/market.py')
market = importlib.util.module_from_spec(SPEC)
with mock.patch.dict('sys.modules', {'psycopg2': types.SimpleNamespace(
        connect=mock.Mock(), Error=type('DatabaseError', (Exception,), {}))}):
    SPEC.loader.exec_module(market)


class DescriptorCursor:
    def __init__(self, ranges):
        self.ranges, self.calls = ranges, []

    def execute(self, query, params):
        self.calls.append((query, params))
        lower, upper = map(int, re.search(r'\$\[(\d+) to (\d+)\]', query).groups())
        self.result = [('BTCUSDT', *([0] * 4),
                        *(value[lower:upper + 1] if isinstance(value, list) else value for value in self.ranges))]

    def fetchall(self):
        return self.result


class DynamicLiveInputTests(unittest.TestCase):
    def rows(self):
        return [dict(currencySymbol='BTCUSDT', currencyAnalysisCode='code' + str(index),
                     currencyAnalysisConfigurationCode='existing') for index in range(101)]

    def testAnalysisInputAcceptsMoreThan100EntriesUnderFileBudget(self):
        rows = self.rows()
        raw = json.dumps({'analyses': rows}).encode()
        self.assertLess(len(raw), 65536)
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(raw)):
            self.assertEqual(readInput(ROOT, 'example.json'), rows)
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(b' ' * 65537)), \
                self.assertRaisesRegex(ValueError, '64 KiB'):
            readInput(ROOT, 'example.json')
        with self.assertRaises(ValueError):
            validate({'analyses': []})
        with self.assertRaises(ValueError):
            validate({'analyses': rows + [rows[-1]]})

    def testLargeAnalysisBatchKeepsOrderedAcknowledgedDispatch(self):
        console = types.SimpleNamespace(_commands=queue.Queue(), _closed=threading.Event(),
            _shutdownRequested=threading.Event(), notify=mock.Mock(), show=mock.Mock(), request=mock.Mock())
        role = LiveCommands(console)
        token = object()
        role._launches[token] = [('addCurrencyAnalysis', row) for row in self.rows()]
        role.dispatchLaunch(token)
        for index in range(101):
            self.assertEqual(console.request.call_count, index + 1)
            self.assertEqual(console.request.call_args.args[2]['currencyAnalysisCode'], 'code' + str(index))
            console.request.call_args.args[3]({'result': True})
        self.assertEqual(console.request.call_count, 101)

    def testLargeAnalysisBatchStopsWhenAnOutcomeIsUnknown(self):
        console = types.SimpleNamespace(_commands=queue.Queue(), _closed=threading.Event(),
            _shutdownRequested=threading.Event(), notify=mock.Mock(), show=mock.Mock(), request=mock.Mock())
        role = LiveCommands(console)
        token = object()
        role._launches[token] = [('addCurrencyAnalysis', row) for row in self.rows()]
        role.dispatchLaunch(token)
        for _ in range(50):
            console.request.call_args.args[3]({'result': True})
        console.request.call_args.args[3](None)
        self.assertEqual(console.request.call_count, 51)
        self.assertIn('50 entries unsent', console.notify.call_args.args[0])

    def testDescriptorHistoryReadsAndMergesAllRangesInBoundedTransfers(self):
        available = [[index * 120, index * 120 + 59] for index in range(5000)]
        cursor = DescriptorCursor([available] * 4 + [[[0, 59]]] * 4)
        result = market._read_history(cursor, ['BTCUSDT'], 600000)
        self.assertEqual(len(cursor.calls), 5)
        for row in result['BTCUSDT'].values():
            self.assertEqual(row['available_seconds'], 300000)
            self.assertEqual(row['good_seconds'], 299940)
            self.assertEqual(row['status'], 'observed')
        for query, _ in cursor.calls:
            lower, upper = map(int, re.search(r'\$\[(\d+) to (\d+)\]', query).groups())
            self.assertLessEqual(upper - lower + 1, 1024)
            self.assertNotIn('jsonb_array_length', query)

    def testDescriptorValidationAlsoChecksRangesPastFormerLimit(self):
        available = [[index * 120, index * 120 + 59] for index in range(5000)]
        available[4500] = [False, 540059]
        cursor = DescriptorCursor([available] * 4 + [None] * 4)
        result = market._read_history(cursor, ['BTCUSDT'], 600000)
        for row in result['BTCUSDT'].values():
            self.assertEqual(row['status'], 'invalid_or_excessive_ranges')
            self.assertIsNone(row['good_seconds'])

    def managerModule(self):
        workers = types.ModuleType('live.core.market_data')
        workers.market = mock.Mock()
        spec = importlib.util.spec_from_file_location('dynamic_live_data_manager',
            ROOT / 'src/live/core/market_data/data_manager.py')
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict('sys.modules', {'live.core.market_data': workers}):
            spec.loader.exec_module(module)
        return module

    def testPostgresMemoryUsesActualCapacityAndSharedBufferRelationship(self):
        module = self.managerModule()
        module._validatePostgresMemory(64, 16, 128 * 1024 ** 3)
        for memory, shared, capacity in ((64, 16, 32 * 1024 ** 3), (64, 64, 128 * 1024 ** 3),
                                         (64, 16, 0), (True, 1, 128 * 1024 ** 3)):
            with self.assertRaises(ValueError):
                module._validatePostgresMemory(memory, shared, capacity)

    def testPostgresConfigurationRetainsLargeSettingsWithoutDockerProbe(self):
        module = self.managerModule()
        manager = module.DataManager.__new__(module.DataManager)
        manager.path_project = 'memory-project'
        with mock.patch('builtins.open', mock.mock_open(read_data=json.dumps(
                dict(pg_memoryLimit=64, pg_sharedBuffer=16)))), \
                mock.patch.object(manager, '_DataManager__saveDataManagerConfig'), \
                mock.patch.object(module.subprocess, 'run') as process:
            manager._DataManager__readDataManagerConfig()
        self.assertEqual(manager._DataManager__config_DataManager['pg_memoryLimit'], 64)
        self.assertEqual(manager._DataManager__config_DataManager['pg_sharedBuffer'], 16)
        process.assert_not_called()

    def testContainerCreationChecksDockerCapacityBeforeCreatingAnything(self):
        module = self.managerModule()
        manager = module.DataManager.__new__(module.DataManager)
        manager._DataManager__config_DataManager = dict(pg_memoryLimit=64, pg_sharedBuffer=16,
            pg_user='synthetic', pg_password='synthetic', pg_dbName='synthetic', pg_directory='memory-db')
        with mock.patch.object(module.psutil, 'virtual_memory', return_value=types.SimpleNamespace(total=128 * 1024 ** 3)), \
                mock.patch.object(module.subprocess, 'run', return_value=types.SimpleNamespace(stdout=str(32 * 1024 ** 3))) as process, \
                self.assertRaisesRegex(ValueError, 'capacity'):
            manager._DataManager__createDockerContainer(12345)
        self.assertEqual(process.call_count, 1)
        self.assertEqual(process.call_args.kwargs['args'][:2], ['docker', 'info'])
        with mock.patch.object(module.psutil, 'virtual_memory', return_value=types.SimpleNamespace(total=128 * 1024 ** 3)), \
                mock.patch.object(module.subprocess, 'run', return_value=types.SimpleNamespace(stdout=str(96 * 1024 ** 3))) as process:
            manager._DataManager__createDockerContainer(12345)
        self.assertEqual(process.call_count, 2)
        self.assertIn('64g', process.call_args.kwargs['args'])
        self.assertIn('shared_buffers=16GB', process.call_args.kwargs['args'])


if __name__ == '__main__':
    unittest.main()
