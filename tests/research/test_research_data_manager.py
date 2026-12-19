import importlib.util
import sys
import types
import threading
import unittest
from pathlib import Path
from unittest import mock

projectPath = Path(__file__).resolve().parents[2]
commonPath  = projectPath / 'src' / 'common'
if str(commonPath) not in sys.path:
    sys.path.insert(0, str(commonPath))


def loadMarketWorker():
    path = projectPath / 'src' / 'research' / 'core' / 'market_data' / 'market.py'
    spec = importlib.util.spec_from_file_location('research_market_worker_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResearchMarketWorkerTests(unittest.TestCase):
    def testRepeatedReadBurstsReuseAllPoolConnections(self):
        module = loadMarketWorker()
        connections = [mock.Mock(closed = False) for index in range(12)]
        for connection in connections:
            connection.info.transaction_status = 0
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch('psycopg2.connect', side_effect = connections) as connect:
            worker = module.Worker('memory-project', config, mock.Mock(), 14567)
            try:
                for burst in range(3):
                    borrowed = [worker._Worker__readPool.getconn() for index in range(12)]
                    self.assertEqual(len(set(borrowed)), 12)
                    for connection in borrowed:
                        worker._Worker__readPool.putconn(connection)
                    self.assertEqual(connect.call_count, 12)
                    for connection in connections:
                        connection.close.assert_not_called()
            finally:
                worker.terminate()
        for connection in connections:
            connection.close.assert_called_once()

    def testManagerUsesExistingResearchConfigurationAndFallsBackOnlyWhenAbsent(self):
        from common.market_data.data_manager import BaseDataManager
        workers = types.ModuleType('research.core.market_data')
        workers.market = mock.Mock()
        path = projectPath / 'src' / 'research' / 'core' / 'market_data' / 'data_manager.py'
        spec = importlib.util.spec_from_file_location('research_data_manager_test', path)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {'research.core.market_data': workers}):
            spec.loader.exec_module(module)
        self.assertTrue(issubclass(module.DataManager, BaseDataManager))
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        for researchExists, expectedFamily in ((True, 'research'), (False, 'live')):
            with self.subTest(researchExists = researchExists), \
                 mock.patch.object(module.os.path, 'isfile', return_value = researchExists), \
                 mock.patch.object(BaseDataManager, 'readDatabaseConfig', return_value = config) as read, \
                 mock.patch.object(module, 'readDatabaseEndpoint', return_value = {'host': 'localhost', 'port': 14567}), \
                 mock.patch.object(BaseDataManager, '_startWorkers') as start:
                module.DataManager('memory-project', mock.Mock(), ('MAIN', 'DATAMANAGER', 'TRADEMANAGER'))
                self.assertEqual(Path(read.call_args.args[0]), Path('memory-project') / 'sys' / 'configs' / expectedFamily / 'core' / 'dmConfig.config')
                self.assertEqual(workers.market.Worker.call_args.kwargs['recipientProcesses'], ('TRADEMANAGER',))
                self.assertEqual(workers.market.Worker.call_args.kwargs['portNumber'], 14567)
                start.assert_called_once()

    def testFreshInitializationOnlyReadsMetadataAndClosesIndependentPool(self):
        module = loadMarketWorker()
        config = {'pg_dbName': 'existing', 'pg_user': 'existing user', 'pg_password': 'existing password'}
        firstPool, secondPool = mock.Mock(), mock.Mock()
        for pool in (firstPool, secondPool):
            pool.getconn.return_value.cursor.return_value.fetchall.return_value = []
        ipcA = mock.Mock()
        workers = []
        with mock.patch.object(module, 'ThreadedConnectionPool', side_effect = [firstPool, secondPool]) as factory:
            try:
                for index in range(2):
                    worker = module.Worker('memory-project', config, ipcA, 14567, recipientProcesses = ('TRADEMANAGER',))
                    workers.append(worker)
                    worker.start()
                    self.assertTrue(worker._Worker__initialized.wait(2.0))
                    self.assertTrue(worker.initialTaskComplete())
                for call in factory.call_args_list:
                    self.assertEqual(call.kwargs['minconn'], 12)
                    self.assertEqual(call.kwargs['maxconn'], 12)
                    self.assertEqual(call.kwargs['password'], config['pg_password'])
                    self.assertEqual(call.kwargs['options'], '-c default_transaction_read_only=on -c statement_timeout=30000')
                    self.assertEqual(call.kwargs['port'], 14567)
                    self.assertEqual(call.kwargs['connect_timeout'], 10)
                for pool in (firstPool, secondPool):
                    connection = pool.getconn.return_value
                    connection.set_session.assert_called_with(readonly = True, autocommit = False)
                    statements = [call.args[0] for call in connection.cursor.return_value.execute.call_args_list]
                    self.assertTrue(statements)
                    self.assertTrue(all(statement.lstrip().upper().startswith('SELECT ') for statement in statements))
                    connection.commit.assert_not_called()
                    pool.putconn.assert_called()
                registered = {call.args[0] for call in ipcA.addFARHandler.call_args_list}
                self.assertEqual(registered, {'fetchMarketData', 'readMarketDBStatus', 'registerCurrecnyInfoSubscription', 'unregisterCurrecnyInfoSubscription'})
                self.assertTrue(all(call.kwargs['targetProcess'] == 'TRADEMANAGER' for call in ipcA.sendPRDEDIT.call_args_list))
                self.assertIsNot(workers[0]._Worker__marketData, workers[1]._Worker__marketData)
            finally:
                for worker in workers:
                    worker.terminate()
        for pool in (firstPool, secondPool):
            pool.closeall.assert_called_once()

    def testMetadataInitializationErrorIsExposedWithoutSchemaCreation(self):
        module = loadMarketWorker()
        pool   = mock.Mock()
        pool.getconn.return_value.cursor.return_value.execute.side_effect = RuntimeError('descriptors missing')
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool):
            worker = module.Worker('memory-project', config, mock.Mock(), 14567)
            try:
                worker.start()
                self.assertTrue(worker._Worker__initialized.wait(2.0))
                self.assertFalse(worker.initialTaskComplete())
                self.assertIsInstance(worker.initializationError, RuntimeError)
                self.assertEqual(str(worker.initializationError), 'descriptors missing')
                statements = pool.getconn.return_value.cursor.return_value.execute.call_args_list
                self.assertEqual(len(statements), 1)
                self.assertTrue(statements[0].args[0].startswith('SELECT '))
            finally:
                worker.terminate()
        pool.closeall.assert_called_once()

    def testSharedFetchHandlerKeepsResearchStopGuard(self):
        module = loadMarketWorker()
        pool   = mock.Mock()
        ipcA   = mock.Mock()
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool), \
             mock.patch.object(module, 'ThreadPoolExecutor') as taskPool:
            worker = module.Worker('memory-project', config, ipcA, 14567)
            callback = next(call.args[1] for call in ipcA.addFARHandler.call_args_list
                            if call.args[0] == 'fetchMarketData')
            from common.market_data.fetcher import MarketDataFetchHandler
            self.assertIsInstance(callback.__self__, MarketDataFetchHandler)
            worker.terminate()
            callback('REQUESTER', 31, 'BTCUSDT', 'kline', [0, 60])
            taskPool.return_value.submit.assert_not_called()
            ipcA.sendFARR.assert_not_called()
        pool.closeall.assert_called_once()

    def testTerminationCancelsActiveMetadataQueryBeforeClosingPool(self):
        module = loadMarketWorker()
        pool   = mock.Mock()
        connection = pool.getconn.return_value
        entered    = threading.Event()
        cancelled  = threading.Event()
        operations = []
        def execute(query):
            entered.set()
            if not cancelled.wait(2.0):
                raise AssertionError('Active metadata query was not cancelled')
            operations.append('query ended')
            raise RuntimeError('query cancelled')
        def cancel():
            operations.append('cancel')
            cancelled.set()
        connection.cursor.return_value.execute.side_effect = execute
        connection.cancel.side_effect = cancel
        pool.putconn.side_effect = lambda connection: operations.append('returned')
        pool.closeall.side_effect = lambda: operations.append('closed')
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool):
            worker = module.Worker('memory-project', config, mock.Mock(), 14567)
            try:
                worker.start()
                self.assertTrue(entered.wait(2.0))
            finally:
                worker.terminate()
        connection.cancel.assert_called_once()
        connection.set_session.assert_called_once_with(readonly = True, autocommit = False)
        self.assertEqual(operations, ['cancel', 'query ended', 'returned', 'closed'])
        self.assertFalse(worker._Worker__thread.is_alive())
        self.assertEqual(worker._Worker__activeConnections, set())
        with self.assertRaisesRegex(RuntimeError, 'stopping'):
            worker._Worker__readPool.getconn()
        pool.getconn.assert_called_once()

    def testReadOnlySessionFailureReturnsBorrowedConnection(self):
        module = loadMarketWorker()
        pool   = mock.Mock()
        pool.getconn.return_value.set_session.side_effect = RuntimeError('session failed')
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool):
            worker = module.Worker('memory-project', config, mock.Mock(), 14567)
            try:
                with self.assertRaisesRegex(RuntimeError, 'session failed'):
                    worker._Worker__readPool.getconn()
                self.assertEqual(worker._Worker__activeConnections, set())
                pool.putconn.assert_called_once_with(pool.getconn.return_value)
            finally:
                worker.terminate()
        pool.getconn.return_value.cancel.assert_not_called()
        pool.closeall.assert_called_once()

    def testHandlerRegistrationFailureClosesAllocatedResources(self):
        module = loadMarketWorker()
        pool   = mock.Mock()
        ipcA   = mock.Mock()
        ipcA.addFARHandler.side_effect = RuntimeError('handler registration failed')
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool), \
             mock.patch.object(module, 'ThreadPoolExecutor') as taskPool:
            with self.assertRaisesRegex(RuntimeError, 'handler registration failed'):
                module.Worker('memory-project', config, ipcA, 14567)
        taskPool.return_value.shutdown.assert_called_once_with(wait = True, cancel_futures = True)
        pool.closeall.assert_called_once()

    def testExecutorCreationFailureClosesAllocatedPool(self):
        module = loadMarketWorker()
        pool = mock.Mock()
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool), \
             mock.patch.object(module, 'ThreadPoolExecutor', side_effect = RuntimeError('executor failed')):
            with self.assertRaisesRegex(RuntimeError, 'executor failed'):
                module.Worker('memory-project', config, mock.Mock(), 14567)
        pool.closeall.assert_called_once()

    def testMetadataThreadCreationFailureClosesAllocatedResources(self):
        module = loadMarketWorker()
        pool = mock.Mock()
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool), \
             mock.patch.object(module, 'ThreadPoolExecutor') as taskPool, \
             mock.patch.object(module.threading, 'Thread', side_effect = RuntimeError('thread failed')):
            with self.assertRaisesRegex(RuntimeError, 'thread failed'):
                module.Worker('memory-project', config, mock.Mock(), 14567)
        taskPool.return_value.shutdown.assert_called_once_with(wait = True, cancel_futures = True)
        pool.closeall.assert_called_once()
