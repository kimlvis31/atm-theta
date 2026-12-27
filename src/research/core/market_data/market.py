#ATM Modules
from common.comm import ipc
from common.market_data import fetcher, reader

#Python Modules
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from psycopg2.pool import ThreadedConnectionPool


_STATEMENT_TIMEOUT_MS = 30000


def formatMarketRowsArrays(rows, target, fetchRange):
    """Research GPU transport: original formatted columns in contiguous FP64."""
    import numpy as np
    from research.core.market_data.array_transport import MarketArrays
    from common import auxiliaries, constants
    prefix = {'kline': 11, 'depth': 14, 'aggTrade': 8, 'metric': 5}[target]
    open_index = constants.COMMONDATAINDEXES['openTime'][target]
    begin, end = fetchRange
    # In this epoch range float division cannot round the integer seconds across
    # a minute boundary. Match the canonical truncation for both minute starts
    # and inclusive minute-end timestamps; retain the helper outside this range.
    exact_minutes = constants.KLINTERVAL == constants.KLINE_INTERVAL_ID_1m and all(
        isinstance(value, (int, np.integer)) and 0 <= value <= 2**32 - 1
        for value in (begin, end))
    if exact_minutes:
        timestamps = np.arange(int(begin) // 60 * 60, int(end) // 60 * 60 + 1, 60, dtype = np.int64)
    else:
        timestamps = np.asarray(auxiliaries.getTimestampList_byRange(
            intervalID = constants.KLINTERVAL, mrktReg = None,
            timestamp_beg = begin, timestamp_end = end,
            lastTickInclusive = True), dtype = np.int64)
    values = np.full((len(timestamps), prefix + 2), np.nan, dtype = np.float64)
    values[:, 0] = timestamps
    values[:, 1] = timestamps + constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL] - 1
    values[:, prefix] = True
    values[:, prefix + 1] = constants.FORMATTEDDATATYPE_DUMMY
    # The usual complete, ordered SQL result needs no timestamp dictionary or
    # per-row formatted tuples. Compare exact keys before any FP64 conversion.
    complete = False
    if len(rows) and len(rows) == len(timestamps):
        # Object comparison preserves exact SQL keys before numeric conversion:
        # float coercion could otherwise turn a nonmatching large/fractional
        # timestamp into a matching integer. No Python per-row matching loop.
        from operator import itemgetter
        keys = np.fromiter(map(itemgetter(open_index), rows), dtype = object, count = len(rows))
        complete = np.array_equal(keys, timestamps)
    if rows and complete:
        reader._diagnostic('market_data_missing', 0, stage = target, reason = 'research_database_read')
        source = np.asarray(rows, dtype = np.float64)
        values[:, :prefix] = source[:, :prefix]
        values[:, prefix + 1] = source[:, prefix]
    elif rows:
        # Match formatMarketRows' final duplicate wins, irrespective of SQL
        # ordering, and ignore rows outside the requested minute grid.
        last = {row[open_index]: index for index, row in enumerate(rows)}
        indices = np.fromiter((last.get(timestamp, -1) for timestamp in timestamps),
                              dtype = np.int64, count = len(timestamps))
        positions = np.flatnonzero(indices >= 0)
        reader._diagnostic('market_data_duplicates', len(rows)-len(last), stage = target)
        reader._diagnostic('market_data_missing', len(timestamps)-len(positions), stage = target, reason = 'research_database_read')
        if len(positions):
            source = np.asarray([rows[index] for index in indices[positions]], dtype = np.float64)
            values[positions, :prefix] = source[:, :prefix]
            values[positions, prefix + 1] = source[:, prefix]
    if not rows:
        reader._diagnostic('market_data_missing', len(timestamps), stage = target, reason = 'research_database_read')
    return MarketArrays(format = 'research-market-arrays-v1', timestamps = timestamps, values = values)


class Worker:
    #Initialization -------------------------------------------------------------------------------------
    def __init__(self, path_project, dmConfig, ipcA, portNumber, host = 'localhost', recipientProcesses = None):
        #[1]: Research never acquires a designated write connection.
        self.__ipcA         = ipcA
        self.__dmConfig     = dmConfig
        self.__marketData   = dict()
        self.__recipients   = tuple(recipientProcesses or ())
        self.__subscribers  = dict()
        self.__refreshLock  = threading.RLock()
        self.__stopped      = threading.Event()
        self.__initialized  = threading.Event()
        self.__lastRead     = None
        self.__connectionLock = threading.RLock()
        self.__activeConnections = set()
        self.initializationError = None
        #[2]: Retain the full pool between bursts; psycopg2 closes returns above minconn.
        self.__pgPool = ThreadedConnectionPool(minconn  = 12,
                                               maxconn  = 12,
                                               dbname   = dmConfig['pg_dbName'],
                                               user     = dmConfig.get('pg_readUser', dmConfig['pg_user']),
                                               password = dmConfig.get('pg_readPassword', dmConfig['pg_password']),
                                               host     = host,
                                               port     = portNumber,
                                               options  = f'-c default_transaction_read_only=on -c statement_timeout={_STATEMENT_TIMEOUT_MS}',
                                               connect_timeout = 10)
        self.__readPool = SimpleNamespace(getconn = self.__getReadConnection, putconn = self.__putReadConnection)
        try:
            self.__taskPool = ThreadPoolExecutor(max_workers = 10, thread_name_prefix = 'research_market_read')
            try:
                self.__thread = threading.Thread(target = self.__processLoop, name = 'research_market_metadata')
            except BaseException:
                self.__taskPool.shutdown(wait = True, cancel_futures = True)
                raise
        except BaseException:
            self.__pgPool.closeall()
            raise

        #[2]: Only query and subscription operations are exposed.
        handlers = {'readMarketDBStatus':                 self.__far_readMarketDBStatus,
                     'registerCurrecnyInfoSubscription':   self.__far_registerCurrencyInfoSubscription,
                     'unregisterCurrecnyInfoSubscription': self.__far_unregisterCurrencyInfoSubscription}
        try:
            self.__marketDataFetchHandler = fetcher.MarketDataFetchHandler(ipcA             = ipcA,
                                                                            executionThread  = ipc._THREADTYPE_AT,
                                                                            executorProvider = lambda: self.__taskPool,
                                                                            fetchFunction    = self.fetchMarketData,
                                                                            onError          = self.__onFetchError,
                                                                            canSubmit        = lambda: not self.__stopped.is_set())
            from research.core.market_data.shared_transport import ArrayFetchHandler
            self.__marketDataArrayFetchHandler = ArrayFetchHandler(
                ipcA = ipcA, executionThread = ipc._THREADTYPE_AT,
                executorProvider = lambda: self.__taskPool,
                fetchFunction = self.fetchMarketDataArrays, onError = self.__onFetchError,
                canSubmit = lambda: not self.__stopped.is_set())
            for functionID, handler in handlers.items():
                ipcA.addFARHandler(functionID, handler, executionThread = ipc._THREADTYPE_AT, immediateResponse = False)
        except BaseException:
            self.terminate()
            raise

    #Lifecycle ------------------------------------------------------------------------------------------
    def start(self):
        self.__thread.start()

    def initialTaskComplete(self):
        return self.__initialized.is_set() and self.initializationError is None

    def terminate(self):
        self.__stopped.set()
        #[1]: Cancel only this worker's borrowed connections before joining.
        with self.__connectionLock:
            connections = tuple(self.__activeConnections)
        for connection in connections:
            try:
                connection.cancel()
            except Exception:
                self.__logger('Market query cancellation failed; the statement timeout remains active', traceback.format_exc())
        if self.__thread.ident is not None and self.__thread is not threading.current_thread():
            self.__thread.join()
        self.__taskPool.shutdown(wait = True, cancel_futures = True)
        self.__pgPool.closeall()

    def __getReadConnection(self):
        #[1]: Reject new borrows after shutdown, including a concurrent pool wait.
        if self.__stopped.is_set():
            raise RuntimeError('Research market worker is stopping')
        started = time.perf_counter()
        try:
            connection = self.__pgPool.getconn()
        except Exception as error:
            reader._storageError(error, 'research_connection')
            raise
        reader._diagnostic('market_db_connection_wait_ms', (time.perf_counter()-started)*1000, stage = 'research')
        reader._incident('market_db_failure', recovered = True, stage = 'research_connection')
        with self.__connectionLock:
            if self.__stopped.is_set():
                self.__pgPool.putconn(connection)
                raise RuntimeError('Research market worker is stopping')
            self.__activeConnections.add(connection)
        try:
            connection.set_session(readonly = True, autocommit = False)
        except BaseException:
            self.__putReadConnection(connection)
            raise
        return connection

    def __putReadConnection(self, connection):
        with self.__connectionLock:
            self.__activeConnections.discard(connection)
        self.__pgPool.putconn(connection)

    def __processLoop(self):
        #[1]: Existing descriptors are the sole initialization source.
        try:
            self.__refreshMetadata(force = True)
        except Exception as error:
            self.initializationError = error
            return
        finally:
            self.__initialized.set()

        #[2]: Refresh metadata even when the Live application is not running.
        while not self.__stopped.wait(2.0):
            try:
                self.__refreshMetadata(force = True)
            except Exception:
                self.__logger('Market metadata refresh failed', traceback.format_exc())

    def __refreshMetadata(self, force = False):
        with self.__refreshLock:
            if not force and self.__lastRead is not None and time.monotonic() - self.__lastRead < 1.0:
                return
            pgConn   = None
            pgCursor = None
            try:
                pgConn = self.__getReadConnection()
                pgCursor = pgConn.cursor()
                metadata = reader.readDescriptors(pgCursor)
                reader._incident('market_db_failure', recovered = True, stage = 'research_metadata')
            except Exception as error:
                reader._storageError(error, 'research_metadata')
                raise
            finally:
                if pgCursor is not None:
                    pgCursor.close()
                if pgConn is not None:
                    try:
                        pgConn.rollback()
                    finally:
                        self.__putReadConnection(pgConn)
            for data in metadata.values():
                data['collecting']  = (False, False)
                data['info_server'] = None
            changed = metadata != self.__marketData
            self.__marketData = metadata
            self.__lastRead   = time.monotonic()
            if changed or force:
                for recipient in self.__recipients:
                    self.__ipcA.sendPRDEDIT(targetProcess = recipient, prdAddress = 'CURRENCIES', prdContent = metadata)
                for symbol, subscribers in self.__subscribers.items():
                    if symbol not in metadata:
                        continue
                    for recipient in subscribers:
                        if recipient in self.__recipients:
                            continue
                        self.__ipcA.sendPRDEDIT(targetProcess = recipient, prdAddress = ('CURRENCIES', symbol), prdContent = metadata[symbol])
                if changed:
                    recipients = set(name for name in self.__recipients if name in ('TRADEMANAGER', 'SIMULATIONMANAGER'))
                    for subscribers in self.__subscribers.values():
                        recipients.update(subscribers)
                    updates = [{'symbol': symbol, 'id': '_ONFIRSTSUBSCRIPTION'} for symbol in metadata]
                    for recipient in recipients:
                        self.__ipcA.sendFAR(targetProcess = recipient, functionID = 'onCurrenciesUpdate', functionParams = {'updatedContents': updates}, farrHandler = None)

    def __logger(self, message, details):
        logType = 'Error'
        if self.__dmConfig.get(f'print_{logType}', True):
            print(f'[DATAMANAGER-MARKETDATAWORKER] {message}\n{details}')

    #Queries --------------------------------------------------------------------------------------------
    def fetchMarketData(self, symbol, target, fetchRange):
        self.__refreshMetadata()
        with self.__refreshLock:
            metadata = self.__marketData.copy()
        return reader.fetchMarketData(self.__readPool, metadata, symbol, target, fetchRange)

    def fetchMarketDataArrays(self, symbol, target, fetchRange, shared = None):
        self.__refreshMetadata()
        with self.__refreshLock:
            metadata = self.__marketData.copy()
        result = reader.fetchMarketData(self.__readPool, metadata, symbol, target, fetchRange,
                                       rowFormatter = formatMarketRowsArrays)
        if shared is not None and result['result'] == 'SDF':
            from research.core.market_data.shared_transport import write_shared
            try:
                result = dict(result, data = write_shared(result['data'], shared))
            except Exception as error:
                # Keep the original arrays on partial writes or attachment
                # failure. The consumer owns and releases its reserved slot.
                result = dict(result, sharedFallback = type(error).__name__)
        return result

    def __onFetchError(self, error):
        self.__logger('Market data query failed', traceback.format_exc())

    def __readDBStatus(self, requester, requestID):
        status = {'location': self.__dmConfig.get('pg_directory'), 'driveSize_total': None, 'driveSize_used': None,
                   'driveSize_free': None, 'size_total': None, 'size_beforeCompression': None, 'size_afterCompression': None}
        pgConn   = None
        pgCursor = None
        try:
            pgConn = self.__getReadConnection()
            pgCursor = pgConn.cursor()
            pgCursor.execute('SELECT pg_database_size(current_database())')
            status['size_total'] = pgCursor.fetchone()[0]
            result = {'type': 'market', 'result': True, 'dbStatus': status, 'message': 'DB Status Succesfully Read!'}
        except Exception as error:
            result = {'type': 'market', 'result': False, 'dbStatus': status, 'message': str(error)}
        finally:
            if pgCursor is not None:
                pgCursor.close()
            if pgConn is not None:
                try:
                    pgConn.rollback()
                finally:
                    self.__putReadConnection(pgConn)
        self.__ipcA.sendFARR(targetProcess = requester, functionResult = result, requestID = requestID, complete = True)

    def __far_readMarketDBStatus(self, requester, requestID):
        if not self.__stopped.is_set():
            self.__taskPool.submit(self.__readDBStatus, requester, requestID)

    #Subscriptions --------------------------------------------------------------------------------------
    def __far_registerCurrencyInfoSubscription(self, requester, symbol):
        self.__refreshMetadata()
        with self.__refreshLock:
            if symbol not in self.__marketData:
                return
            self.__subscribers.setdefault(symbol, set()).add(requester)
            self.__ipcA.sendPRDEDIT(targetProcess = requester, prdAddress = ('CURRENCIES', symbol), prdContent = self.__marketData[symbol])
            self.__ipcA.sendFAR(targetProcess = requester, functionID = 'onCurrenciesUpdate', functionParams = {'updatedContents': [{'symbol': symbol, 'id': '_ONFIRSTSUBSCRIPTION'}]}, farrHandler = None)

    def __far_unregisterCurrencyInfoSubscription(self, requester, symbol):
        with self.__refreshLock:
            self.__subscribers.get(symbol, set()).discard(requester)
            self.__ipcA.sendPRDREMOVE(targetProcess = requester, prdAddress = ('CURRENCIES', symbol))
