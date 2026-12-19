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
    def testCompactTransportUsesForkingPicklerWithoutChangingPayloadValues(self):
        from multiprocessing.reduction import ForkingPickler
        import numpy as np
        from research.core.market_data.array_transport import MarketArrays
        module = loadMarketWorker()
        for target, prefix in (('kline', 11), ('depth', 14), ('aggTrade', 8), ('metric', 5)):
            rows = [(stamp, stamp + 59, *([1.125] * (prefix - 2)), index % 5)
                    for index, stamp in enumerate(range(0, 300 * 60, 60))]
            payload = module.formatMarketRowsArrays(rows, target, (0, 299 * 60))
            encoded = ForkingPickler.dumps(payload)
            self.assertLess(len(encoded), len(ForkingPickler.dumps(dict(payload))))
            restored = ForkingPickler.loads(encoded)
            self.assertIsInstance(restored, dict)
            self.assertEqual(restored['format'], payload['format'])
            for field in ('timestamps', 'values'):
                self.assertEqual(restored[field].dtype, payload[field].dtype)
                self.assertTrue(restored[field].flags.c_contiguous)
                np.testing.assert_array_equal(restored[field].view(np.uint64), payload[field].view(np.uint64))
        for variant in ('gap', 'close', 'closed', 'open', 'source_float', 'source_negative_zero',
                        'source_uint16', 'source_int16', 'source_uint64', 'empty'):
            with self.subTest(variant = variant):
                timestamps = np.arange(5, dtype = np.int64) * 60
                values = np.zeros((5, 7), dtype = np.float64)
                values[:, 0] = timestamps
                values[:, 1] = timestamps + 59
                values[:, -2] = 1
                values[:, 2] = np.nan
                if variant == 'gap': timestamps[-1] += 60
                elif variant == 'close': values[2, 1] += 1
                elif variant == 'closed': values[2, -2] = 0
                elif variant == 'open': values[2, 0] += 1
                elif variant == 'source_float': values[:, -1] = .125
                elif variant == 'source_negative_zero': values[:, -1] = -0.
                elif variant == 'source_uint16': values[:, -1] = 256
                elif variant == 'source_int16': values[:, -1] = -129
                elif variant == 'source_uint64': values[:, -1] = 2.**63
                elif variant == 'empty': timestamps, values = timestamps[:0], values[:0]
                payload = MarketArrays(format = 'research-market-arrays-v1', timestamps = timestamps, values = values)
                restored = ForkingPickler.loads(ForkingPickler.dumps(payload))
                for field in ('timestamps', 'values'):
                    np.testing.assert_array_equal(restored[field].view(np.uint64), payload[field].view(np.uint64))

    def testCompactRowsPreserveOriginalColumnsDuplicatesAndMissingMinutes(self):
        import pickle
        import numpy as np
        module = loadMarketWorker()
        for target, prefix in (('kline', 11), ('depth', 14), ('aggTrade', 8), ('metric', 5)):
            def row(timestamp, source = 0, amount = 1.25):
                return (timestamp, timestamp + 59, *([amount] * (prefix - 2)), source)
            complete = [row(timestamp) for timestamp in (60, 120, 180, 240)]
            irregular = [row(240, 4, None), row(120, 1), row(60), row(120, 3, 9.5), row(999)]
            for rows in (complete, irregular, []):
                with self.subTest(target = target, rows = len(rows)):
                    expected = module.reader.formatMarketRows(rows, target, (61, 240))
                    found = module.formatMarketRowsArrays(rows, target, (61, 240))
                    self.assertEqual(found['format'], 'research-market-arrays-v1')
                    self.assertEqual(found['timestamps'].dtype, np.dtype('int64'))
                    self.assertEqual(found['values'].dtype, np.dtype('float64'))
                    self.assertTrue(found['timestamps'].flags.c_contiguous)
                    self.assertTrue(found['values'].flags.c_contiguous)
                    np.testing.assert_array_equal(found['timestamps'], [item[0] for item in expected])
                    np.testing.assert_array_equal(found['values'], np.asarray(expected, dtype = np.float64))
                    restored = pickle.loads(pickle.dumps(found))
                    np.testing.assert_array_equal(restored['values'], found['values'])
                    np.testing.assert_array_equal(restored['timestamps'], found['timestamps'])

    def testCompactFetchSharesOriginalQueryRangesErrorsAndReadOnlyCleanup(self):
        import numpy as np
        module = loadMarketWorker()
        pool, ipcA = mock.Mock(), mock.Mock()
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        metadata = {'BTCUSDT': {'klines_availableRanges': [(0, 600)]}}
        cursor = pool.getconn.return_value.cursor.return_value
        cursor.fetchall.return_value = [(0, 59, 1., 2., .5, 1.5, 7, 8., 9., 4., 5., 0)]
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool):
            worker = module.Worker('memory-project', config, ipcA, 14567)
            worker._Worker__marketData = metadata
            try:
                with mock.patch.object(worker, '_Worker__refreshMetadata'):
                    ordinary = worker.fetchMarketData('BTCUSDT', 'kline', (0, 60))
                    compact = worker.fetchMarketDataArrays('BTCUSDT', 'kline', (0, 60))
                    self.assertEqual(compact['result'], ordinary['result'])
                    self.assertEqual(compact['fetchRange'], ordinary['fetchRange'])
                    np.testing.assert_array_equal(compact['data']['values'], np.asarray(ordinary['data'], dtype = np.float64))
                    for symbol, target, fetch_range, code in (('MISSING', 'kline', (0, 60), 'SNF'),
                            ('BTCUSDT', 'unknown', (0, 60), 'UDT'), ('BTCUSDT', 'kline', (1200, 1260), 'DNA')):
                        self.assertEqual(worker.fetchMarketDataArrays(symbol, target, fetch_range), {'result': code, 'data': None})
                    self.assertEqual(cursor.execute.call_args_list, [mock.call(module.reader.PGQUERY_READFROMDB['kline'], ('BTCUSDT', 0, 60))] * 2)
                    self.assertEqual(pool.getconn.return_value.rollback.call_count, 2)
                    self.assertEqual(pool.putconn.call_count, 2)
                    pool.getconn.return_value.set_session.assert_called_with(readonly = True, autocommit = False)
                    cursor.execute.side_effect = RuntimeError('query failed')
                    with self.assertRaisesRegex(RuntimeError, 'query failed'):
                        worker.fetchMarketDataArrays('BTCUSDT', 'kline', (0, 60))
                    self.assertEqual(pool.getconn.return_value.rollback.call_count, 3)
                    self.assertEqual(pool.putconn.call_count, 3)
                    self.assertEqual(cursor.close.call_count, 3)
                    pool.getconn.return_value.commit.assert_not_called()
            finally:
                worker.terminate()

    def testCompactHandlerRetainsErrorReplyAndStopGuard(self):
        module = loadMarketWorker()
        pool, ipcA = mock.Mock(), mock.Mock()
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = pool), \
             mock.patch.object(module, 'ThreadPoolExecutor') as executor:
            worker = module.Worker('memory-project', config, ipcA, 14567)
            callback = next(call.args[1] for call in ipcA.addFARHandler.call_args_list
                            if call.args[0] == 'fetchMarketDataArrays')
            try:
                callback('REQUESTER', 31, 'BTCUSDT', 'kline', [0, 60])
                submitted = executor.return_value.submit.call_args.args
                with mock.patch.object(worker, '_Worker__refreshMetadata'), \
                     mock.patch.object(module.reader, 'fetchMarketData', side_effect = RuntimeError('query failed')), \
                     mock.patch.object(worker, '_Worker__logger'):
                    submitted[0](*submitted[1:])
                ipcA.sendFARR.assert_called_once_with(targetProcess = 'REQUESTER',
                    functionResult = {'result': 'UEO', 'data': None}, requestID = 31, complete = True)
            finally:
                worker.terminate()
            executor.return_value.submit.reset_mock()
            callback('REQUESTER', 32, 'BTCUSDT', 'kline', [0, 60])
            executor.return_value.submit.assert_not_called()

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
                self.assertEqual(registered, {'fetchMarketData', 'fetchMarketDataArrays', 'readMarketDBStatus', 'registerCurrecnyInfoSubscription', 'unregisterCurrecnyInfoSubscription'})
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


class ResearchArrayFormattingFastPathTests(unittest.TestCase):
    def test_exact_minute_grid_uses_array_generation_and_matches_reader(self):
        import numpy as np
        from common import auxiliaries
        module = loadMarketWorker()
        for bounds in ((0, 0), (0, 180), (180, 60), (60, 240), (0, 239), (61, 239)):
            rows = [(stamp, stamp + 59, 1., None, 2., 3) for stamp in range(0, 300, 60)]
            expected = module.reader.formatMarketRows(rows, 'metric', bounds)
            with mock.patch.object(auxiliaries, 'getTimestampList_byRange', side_effect = AssertionError('slow grid')):
                actual = module.formatMarketRowsArrays(rows, 'metric', bounds)
            np.testing.assert_array_equal(actual['timestamps'], [row[0] for row in expected])
            expected_values = np.asarray(expected, dtype = np.float64) if expected else np.empty((0, 7))
            np.testing.assert_array_equal(actual['values'], expected_values)

    def test_vectorized_matching_keeps_duplicates_sparse_and_fractional_keys(self):
        from decimal import Decimal
        import numpy as np
        module = loadMarketWorker()
        def row(stamp, value = 1.): return (stamp, 59, value, None, 2., 3)
        variants = ([row(0), row(60), row(120)],
                    [row(0), row(60), row(60, 9.)],
                    [row(120), row(0), row(60)],
                    [row(60)],
                    [row(0), row(Decimal('60.00000000000000000001')), row(120)])
        for rows in variants:
            for bounds in ((0, 120), (1, 121), (-61, 61)):
                with self.subTest(rows = rows, bounds = bounds):
                    expected = module.reader.formatMarketRows(rows, 'metric', bounds)
                    actual = module.formatMarketRowsArrays(rows, 'metric', bounds)
                    np.testing.assert_array_equal(actual['timestamps'], [row[0] for row in expected])
                    np.testing.assert_array_equal(actual['values'], np.asarray(expected, dtype = np.float64))


def _writeSharedMarketChild(descriptor, connection):
    """Spawn-safe producer: send only the completion descriptor through IPC."""
    from research.core.market_data.shared_transport import write_shared
    import numpy as np
    count, columns = descriptor['count'], descriptor['columns']
    payload = dict(format = 'research-market-arrays-v1', timestamps = np.arange(count, dtype = np.int64) * 60,
                   values = np.arange(count * columns, dtype = np.float64).reshape(count, columns))
    try:
        connection.send(write_shared(payload, descriptor))
    finally:
        connection.close()


class ResearchSharedMarketTransportTests(unittest.TestCase):
    def test_shared_completion_transfers_exact_bits_and_releases_consumer_slot(self):
        import numpy as np
        from multiprocessing import shared_memory
        from multiprocessing.reduction import ForkingPickler
        from research.core.market_data.shared_transport import SharedMarketSlots, write_shared
        slots = SharedMarketSlots()
        descriptor = slots.reserve(128, 13)
        self.assertIsNotNone(descriptor)
        payload = dict(format = 'research-market-arrays-v1', timestamps = np.arange(128, dtype = np.int64) * 60,
                       values = np.arange(128 * 13, dtype = np.float64).reshape(128, 13))
        payload['values'][3, 4] = float('nan')
        payload['values'][5, 6] = -0.
        try:
            completion = write_shared(payload, descriptor)
            self.assertLess(len(ForkingPickler.dumps(completion)), 512)
            actual = slots.receive(descriptor, completion)
            for field in ('timestamps', 'values'):
                np.testing.assert_array_equal(actual[field].view(np.uint64), payload[field].view(np.uint64))
                self.assertTrue(actual[field].flags.owndata)
            self.assertEqual(slots.stats()['shared_responses'], 1)
            self.assertEqual(slots.stats()['shared_bytes'], descriptor['size'])
            self.assertEqual(slots.stats()['active_slots'], 0)
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name = descriptor['name'])
        finally:
            slots.close()

    def test_spawned_producer_attaches_to_consumer_owned_slot(self):
        import multiprocessing
        import numpy as np
        from research.core.market_data.shared_transport import SharedMarketSlots
        slots = SharedMarketSlots()
        descriptor = slots.reserve(64, 7)
        self.assertIsNotNone(descriptor)
        context = multiprocessing.get_context('spawn')
        incoming, outgoing = context.Pipe(duplex = False)
        child = context.Process(target = _writeSharedMarketChild, args = (descriptor, outgoing))
        try:
            child.start()
            outgoing.close()
            self.assertTrue(incoming.poll(10), 'Shared market producer did not respond')
            actual = slots.receive(descriptor, incoming.recv())
            child.join(10)
            self.assertEqual(child.exitcode, 0)
            np.testing.assert_array_equal(actual['timestamps'], np.arange(64, dtype = np.int64) * 60)
            np.testing.assert_array_equal(actual['values'], np.arange(64 * 7, dtype = np.float64).reshape(64, 7))
            self.assertEqual(slots.stats()['active_bytes'], 0)
        finally:
            incoming.close()
            outgoing.close()
            if child.pid is not None and child.is_alive():
                child.terminate()
                child.join(10)
            slots.close()

    def test_bounded_slots_allocation_failure_and_close_are_queue_safe(self):
        from multiprocessing import shared_memory
        from research.core.market_data import shared_transport as transport
        slots = transport.SharedMarketSlots(max_slots = 1, max_bytes = 1024)
        descriptor = slots.reserve(8, 7)
        self.assertIsNotNone(descriptor)
        try:
            self.assertIsNone(slots.reserve(8, 7))
            self.assertEqual(slots.stats()['active_slots'], 1)
            slots.close()
            slots.close()
            self.assertEqual(slots.stats()['active_slots'], 0)
            self.assertIsNone(slots.reserve(8, 7))
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name = descriptor['name'])
        finally:
            slots.close()
        with mock.patch.object(transport, '_allocate', side_effect = OSError('capacity')):
            other = transport.SharedMarketSlots()
            try:
                self.assertIsNone(other.reserve(8, 7))
                self.assertEqual(other.stats()['allocation_failures'], 1)
            finally:
                other.close()

    def test_queue_fallback_discards_partial_shared_writes(self):
        import numpy as np
        from research.core.market_data import shared_transport as transport
        module = loadMarketWorker()
        slots = transport.SharedMarketSlots()
        descriptor = slots.reserve(2, 7)
        self.assertIsNotNone(descriptor)
        payload = dict(format = 'research-market-arrays-v1', timestamps = np.array([0, 60], dtype = np.int64),
                       values = np.arange(14, dtype = np.float64).reshape(2, 7))
        config = {'pg_dbName': 'existing', 'pg_user': 'user', 'pg_password': 'password'}
        with mock.patch.object(module, 'ThreadedConnectionPool', return_value = mock.Mock()):
            worker = module.Worker('memory-project', config, mock.Mock(), 14567)
            try:
                native_array = transport.np.ndarray
                calls = [0]
                def partial_write(*args, **kwargs):
                    calls[0] += 1
                    if calls[0] == 2:
                        raise OSError('mapping write failed')
                    return native_array(*args, **kwargs)
                with mock.patch.object(worker, '_Worker__refreshMetadata'), \
                     mock.patch.object(module.reader, 'fetchMarketData', return_value = {'result': 'SDF', 'data': payload}), \
                     mock.patch.object(transport.np, 'ndarray', side_effect = partial_write):
                    result = worker.fetchMarketDataArrays('TEST', 'metric', (0, 119), shared = descriptor)
                self.assertEqual(result['sharedFallback'], 'OSError')
                actual = slots.receive(descriptor, result['data'])
                self.assertIs(actual, payload)
                self.assertEqual(slots.stats()['queue_responses'], 1)
                self.assertEqual(slots.stats()['active_slots'], 0)
            finally:
                worker.terminate()
                slots.close()

    def test_wrong_response_and_bounds_never_read_another_mapping(self):
        from research.core.market_data import shared_transport as transport
        slots = transport.SharedMarketSlots()
        descriptor = slots.reserve(2, 7)
        self.assertIsNotNone(descriptor)
        try:
            wrong = dict(descriptor, count = 3)
            with self.assertRaises(ValueError):
                slots.receive(descriptor, wrong)
            self.assertEqual(slots.stats()['active_slots'], 0)
            self.assertEqual(slots.stats()['receive_failures'], 1)
            with self.assertRaises(ValueError):
                transport.write_shared({}, dict(descriptor, name = '../unowned'))
            self.assertIsNone(slots.reserve(2**62, 7))
        finally:
            slots.close()

    def test_linux_small_shm_and_failed_backing_reservation_fall_back_before_writes(self):
        from research.core.market_data import shared_transport as transport
        slots = transport.SharedMarketSlots()
        try:
            with mock.patch.object(transport.os, 'name', 'posix'), \
                 mock.patch.object(transport.sys, 'platform', 'linux'), \
                 mock.patch.object(transport.os, 'posix_fallocate', create = True), \
                 mock.patch.object(transport.os, 'statvfs', create = True,
                                   return_value = types.SimpleNamespace(f_bavail = 0, f_frsize = 4096)), \
                 mock.patch.object(transport.shared_memory, 'SharedMemory') as allocate:
                self.assertIsNone(slots.reserve(8, 7))
                allocate.assert_not_called()
            memory = mock.Mock(name = 'allocated')
            memory.name = 'atm_research_' + 'a' * 32
            with mock.patch.object(transport.os, 'name', 'posix'), \
                 mock.patch.object(transport.sys, 'platform', 'linux'), \
                 mock.patch.object(transport.os, 'posix_fallocate', create = True, side_effect = OSError('ENOSPC')), \
                 mock.patch.object(transport.os, 'statvfs', create = True,
                                   return_value = types.SimpleNamespace(f_bavail = 1024, f_frsize = 4096)), \
                 mock.patch.object(transport.os, 'O_NOFOLLOW', 0, create = True), \
                 mock.patch.object(transport.os, 'open', return_value = 99), \
                 mock.patch.object(transport.os, 'close') as close_fd, \
                 mock.patch.object(transport.shared_memory, 'SharedMemory', return_value = memory):
                self.assertIsNone(slots.reserve(8, 7))
                memory.close.assert_called_once()
                memory.unlink.assert_called_once()
                close_fd.assert_called_once_with(99)
            self.assertEqual(slots.stats()['active_slots'], 0)
        finally:
            slots.close()


class ResearchSharedMarketLifecycleTests(unittest.TestCase):
    def pending(self):
        import numpy as np
        from research.core.simulation.simulation import Simulation
        from research.core.market_data.shared_transport import SharedMarketSlots
        sim = object.__new__(Simulation)
        slots = SharedMarketSlots()
        self.addCleanup(slots.close)
        descriptor = slots.reserve(2, 7)
        self.assertIsNotNone(descriptor)
        sim.ipcA = mock.Mock()
        sim.ipcA.sendFAR.return_value = 2
        sim._Simulation__status = 'PROCESSING'
        sim._Simulation__device = 'GPU'
        sim._Simulation__simulationCode = 'shared-test'
        sim._Simulation__simulationSummary = None
        sim._Simulation__marketSharedSlots = slots
        sim._Simulation__marketTransportClosed = False
        sim._Simulation__data_fetchRIDs = {1: dict(symbol = 'TEST', target = 'metric', fetchGroupID = 0,
                                                shared = descriptor, fetchRange = (0, 119))}
        sim._Simulation__data_fetchGroups = {0: dict(arrayInput = True, rIDs = {1})}
        payload = dict(format = 'research-market-arrays-v1', timestamps = np.array([0, 60], dtype = np.int64),
                       values = np.arange(14, dtype = np.float64).reshape(2, 7))
        return sim, slots, descriptor, payload

    def test_failed_shared_read_retries_queue_once_and_late_original_replies_are_ignored(self):
        sim, slots, descriptor, payload = self.pending()
        response = sim._Simulation__farr_onDataFetchResponse
        response('DATAMANAGER', 1, {'result': 'SDF', 'data': dict(descriptor, count = 3)})
        sim.ipcA.sendFAR.assert_called_once()
        request = sim.ipcA.sendFAR.call_args.kwargs
        self.assertEqual(request['functionID'], 'fetchMarketDataArrays')
        self.assertEqual(request['functionParams'], {'symbol': 'TEST', 'target': 'metric', 'fetchRange': (0, 119)})
        self.assertEqual(set(sim._Simulation__data_fetchRIDs), {2})
        self.assertEqual(sim._Simulation__data_fetchGroups[0]['rIDs'], {2})
        self.assertEqual(slots.stats()['active_slots'], 0)
        for old_result in ({'result': 'SDF', 'data': descriptor}, {'result': 'UEO', 'data': None}):
            response('DATAMANAGER', 1, old_result)
        self.assertEqual(sim.ipcA.sendFAR.call_count, 1)
        self.assertEqual(sim.getStatus(), 'PROCESSING')
        response('DATAMANAGER', 2, {'result': 'SDF', 'data': payload})
        self.assertEqual(sim._Simulation__data_fetchGroups[0]['rIDs'], set())
        self.assertIs(sim._Simulation__data_fetchGroups[0]['arrays']['TEST']['metric'][0], payload)
        self.assertEqual(slots.stats()['queue_responses'], 1)
        self.assertEqual(sim.ipcA.sendFAR.call_count, 1)

    def test_error_completion_and_gpu_release_close_pending_slots_and_suppress_late_fetches(self):
        for status in ('ERROR', 'COMPLETED', 'GPU_RELEASE'):
            with self.subTest(status = status):
                sim, slots, descriptor, payload = self.pending()
                if status == 'GPU_RELEASE':
                    sim._Simulation__releaseGPUInputs()
                else:
                    sim._Simulation__updateStatus(status)
                self.assertEqual(slots.stats()['active_slots'], 0)
                sim.ipcA.sendFAR.reset_mock()
                sim._Simulation__farr_onDataFetchResponse('DATAMANAGER', 1, {'result': 'SDF', 'data': descriptor})
                sim._Simulation__sendMarketDataFetchRequests()
                sim.ipcA.sendFAR.assert_not_called()

    def test_manual_remove_and_simulator_terminate_release_slots_and_block_late_retries(self):
        from collections import deque
        from research.core.simulation.simulator import Simulator
        for action in ('remove', 'terminate'):
            with self.subTest(action = action):
                sim, slots, descriptor, payload = self.pending()
                manager = object.__new__(Simulator)
                manager.ipcA = mock.Mock()
                manager._Simulator__simulations = {'shared-test': sim}
                manager._Simulator__simulations_currentlyHandling = 'shared-test'
                manager._Simulator__simulations_handlingQueue = deque()
                manager._Simulator__simulations_removalQueue = deque()
                if action == 'remove':
                    manager._Simulator__far_removeSimulation('SIMULATIONMANAGER', 'shared-test')
                else:
                    manager.terminate('MAIN')
                self.assertEqual(slots.stats()['active_slots'], 0)
                sim._Simulation__farr_onDataFetchResponse('DATAMANAGER', 1, {'result': 'SDF', 'data': descriptor})
                sim._Simulation__sendMarketDataFetchRequests()
                sim.ipcA.sendFAR.assert_not_called()
