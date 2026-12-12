import copy
import importlib.util
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

projectPath = Path(__file__).resolve().parents[2]
commonPath  = projectPath / 'src' / 'common'
if str(commonPath) not in sys.path:
    sys.path.insert(0, str(commonPath))

from common.data_manager import BaseDataManager
from common.market_data import reader


class MarketReaderTests(unittest.TestCase):
    def makePool(self, rows):
        pool   = mock.Mock()
        cursor = pool.getconn.return_value.cursor.return_value
        cursor.fetchall.return_value = rows
        return pool, cursor

    def testAllTargetsPreserveTuplesAndDummyFrames(self):
        for target, prefixLength in (('kline', 11), ('depth', 14), ('aggTrade', 8), ('metric', 5)):
            with self.subTest(target = target):
                row = tuple([0, 59] + list(range(prefixLength - 2)) + [7])
                pool, cursor = self.makePool([row])
                metadata = {'BTCUSDT': {f'{target}s_availableRanges': [[0, 180]]}}
                with mock.patch.object(reader.auxiliaries, 'getTimestampList_byRange', return_value = [0, 60]), \
                     mock.patch.object(reader.auxiliaries, 'getNextIntervalTickTimestamp', return_value = 120):
                    response = reader.fetchMarketData(pool, metadata, 'BTCUSDT', target, [0, 60])
                self.assertEqual(response['result'], 'SDF')
                self.assertEqual(response['fetchRange'], [0, 60])
                self.assertEqual(response['data'][0], row[:-1] + (True, 7))
                self.assertEqual(response['data'][1], tuple([60, 119] + [None] * (prefixLength - 2) + [True, reader.constants.FORMATTEDDATATYPE_DUMMY]))
                self.assertEqual(len(response['data'][0]), len(response['data'][1]))
                self.assertTrue(cursor.execute.call_args.args[0].lstrip().startswith('SELECT'))
                self.assertEqual(cursor.execute.call_args.args[1], ('BTCUSDT', 0, 60))
                cursor.close.assert_called_once()
                pool.getconn.return_value.rollback.assert_called_once()
                pool.putconn.assert_called_once_with(pool.getconn.return_value)

    def testFailureCodesDoNotBorrowConnections(self):
        pool = mock.Mock()
        metadata = {'BTCUSDT': {'klines_availableRanges': [[0, 180]]}}
        self.assertEqual(reader.fetchMarketData(pool, metadata, 'UNKNOWN', 'kline', [0, 60]), {'result': 'SNF', 'data': None})
        self.assertEqual(reader.fetchMarketData(pool, metadata, 'BTCUSDT', 'unknown', [0, 60]), {'result': 'UDT', 'data': None})
        self.assertEqual(reader.fetchMarketData(pool, metadata, 'BTCUSDT', 'kline', [240, 300]), {'result': 'DNA', 'data': None})
        pool.getconn.assert_not_called()

    def testQueryFailureStillReturnsConnection(self):
        pool, cursor = self.makePool([])
        cursor.execute.side_effect = RuntimeError('query failed')
        with self.assertRaisesRegex(RuntimeError, 'query failed'):
            reader.fetchMarketData(pool, {'BTCUSDT': {'klines_availableRanges': [[0, 180]]}}, 'BTCUSDT', 'kline', [0, 60])
        cursor.close.assert_called_once()
        pool.getconn.return_value.rollback.assert_called_once()
        pool.putconn.assert_called_once_with(pool.getconn.return_value)

    def testDescriptorQueryUsesExplicitExistingFields(self):
        cursor = mock.Mock()
        row = ('BTCUSDT',) + tuple(range(len(reader.DESCRIPTOR_FIELDS)))
        cursor.fetchall.return_value = [row]
        metadata = reader.readDescriptors(cursor)
        self.assertEqual(metadata['BTCUSDT'], dict(zip(reader.DESCRIPTOR_FIELDS, row[1:])))
        self.assertTrue(cursor.execute.call_args.args[0].startswith('SELECT symbol,'))

    def testReadEndpointDoesNotInitializeOrRewriteProgramConfig(self):
        saved = {'IPC': {'authKey': 'existing key'}, 'marketDB': {'host': 'localhost', 'port': 14567}}
        with mock.patch.object(reader.program_config, '_readConfig', return_value = saved), \
             mock.patch.object(reader.program_config, '_writeConfig') as write:
            endpoint = reader.readDatabaseEndpoint('memory-project')
        self.assertEqual(endpoint, saved['marketDB'])
        self.assertIsNot(endpoint, saved['marketDB'])
        write.assert_not_called()

    def testMissingEndpointFailsExplicitly(self):
        with mock.patch.object(reader.program_config, '_readConfig', return_value = {}):
            with self.assertRaisesRegex(ValueError, 'marketDB endpoint is missing'):
                reader.readDatabaseEndpoint('memory-project')


class DataManagerLifecycleTests(unittest.TestCase):
    def testBaseInitializationDoesNotCallDerivedHooksAndStateIsIndependent(self):
        class Derived(BaseDataManager):
            def _startWorkers(self, workers):
                raise AssertionError('hook called before derived fields are ready')
        first  = Derived('memory-project', mock.Mock(), ('MAIN', 'DATAMANAGER', 'TRADEMANAGER'))
        second = Derived('memory-project', mock.Mock())
        self.assertEqual(first.recipientProcesses, ('TRADEMANAGER',))
        self.assertEqual(second.recipientProcesses, ())
        first._workers['market'] = mock.Mock()
        first.terminate(None)
        first._workers['market'].terminate.assert_called_once()
        self.assertEqual(second._workers, {})
        self.assertTrue(second._processContinue)

    def testInitialWorkerFailureTerminatesOwnedWorkers(self):
        manager = BaseDataManager('memory-project', mock.Mock())
        worker  = mock.Mock(initializationError = RuntimeError('metadata unavailable'))
        worker.initialTaskComplete.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'initialization failed'):
            manager._startWorkers({'market': worker})
        worker.terminate.assert_called_once()

    def testLiveEndpointUpdatePreservesUnknownFieldsUnderSharedLock(self):
        #[1]: Load the actual manager with a mocked market module; no Docker call.
        workers = types.ModuleType('managers.workers.data_manager')
        workers.market = mock.Mock()
        spec   = importlib.util.spec_from_file_location('live_data_manager_test', projectPath / 'src' / 'live' / 'core' / 'managers' / 'data_manager.py')
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {'managers.workers.data_manager': workers}):
            spec.loader.exec_module(module)
        manager = module.DataManager.__new__(module.DataManager)
        BaseDataManager.__init__(manager, 'memory-project', mock.Mock())
        original = {'IPC': {'authKey': 'unchanged', 'ports': {'live-core': 48100}}, 'ordinarySetting': {'retain': True}}
        saved = copy.deepcopy(original)
        lock  = mock.Mock(return_value = nullcontext())
        with mock.patch.object(module.program_config, '_configLock', lock), \
             mock.patch.object(module.program_config, '_readConfig', return_value = saved), \
             mock.patch.object(module.program_config, '_writeConfig') as write:
            manager._DataManager__saveDatabaseEndpoint(14567)
        lock.assert_called_once()
        expected = dict(original, marketDB = {'host': 'localhost', 'port': 14567})
        self.assertEqual(write.call_args.args[1], expected)
        self.assertEqual(write.call_args.args[0], Path('memory-project') / 'sys' / 'configs' / 'common' / 'prog.config')
        self.assertTrue(issubclass(module.DataManager, BaseDataManager))
