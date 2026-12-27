#ATM Modules
from common.comm import ipc
import auxiliaries
import constants
from common.market_data import fetcher, reader

#Python Modules
import time
import os
import termcolor
import pprint
import json
import traceback
import shutil
import threading
import queue
import heapq
import psycopg2
import re
from collections        import deque
from datetime           import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from operator           import itemgetter
from psycopg2           import sql
from psycopg2.pool      import ThreadedConnectionPool
from psycopg2.extras    import execute_values, execute_batch

#External Constants
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

FORMATTEDDATATYPE_FETCHED    = constants.FORMATTEDDATATYPE_FETCHED
FORMATTEDDATATYPE_EMPTY      = constants.FORMATTEDDATATYPE_EMPTY
FORMATTEDDATATYPE_DUMMY      = constants.FORMATTEDDATATYPE_DUMMY
FORMATTEDDATATYPE_STREAMED   = constants.FORMATTEDDATATYPE_STREAMED
FORMATTEDDATATYPE_INCOMPLETE = constants.FORMATTEDDATATYPE_INCOMPLETE
KLINDEX_OPENTIME              = constants.KLINDEX_OPENTIME
KLINDEX_CLOSETIME             = constants.KLINDEX_CLOSETIME
KLINDEX_OPENPRICE             = constants.KLINDEX_OPENPRICE
KLINDEX_HIGHPRICE             = constants.KLINDEX_HIGHPRICE
KLINDEX_LOWPRICE              = constants.KLINDEX_LOWPRICE
KLINDEX_CLOSEPRICE            = constants.KLINDEX_CLOSEPRICE
KLINDEX_NTRADES               = constants.KLINDEX_NTRADES
KLINDEX_VOLBASE               = constants.KLINDEX_VOLBASE
KLINDEX_VOLQUOTE              = constants.KLINDEX_VOLQUOTE
KLINDEX_VOLBASETAKERBUY       = constants.KLINDEX_VOLBASETAKERBUY
KLINDEX_VOLQUOTETAKERBUY      = constants.KLINDEX_VOLQUOTETAKERBUY
KLINDEX_CLOSED                = constants.KLINDEX_CLOSED
KLINDEX_SOURCE                = constants.KLINDEX_SOURCE
DEPTHINDEX_OPENTIME           = constants.DEPTHINDEX_OPENTIME
DEPTHINDEX_CLOSETIME          = constants.DEPTHINDEX_CLOSETIME
DEPTHINDEX_BIDS5              = constants.DEPTHINDEX_BIDS5
DEPTHINDEX_BIDS4              = constants.DEPTHINDEX_BIDS4
DEPTHINDEX_BIDS3              = constants.DEPTHINDEX_BIDS3
DEPTHINDEX_BIDS2              = constants.DEPTHINDEX_BIDS2
DEPTHINDEX_BIDS1              = constants.DEPTHINDEX_BIDS1
DEPTHINDEX_BIDS0              = constants.DEPTHINDEX_BIDS0
DEPTHINDEX_ASKS0              = constants.DEPTHINDEX_ASKS0
DEPTHINDEX_ASKS1              = constants.DEPTHINDEX_ASKS1
DEPTHINDEX_ASKS2              = constants.DEPTHINDEX_ASKS2
DEPTHINDEX_ASKS3              = constants.DEPTHINDEX_ASKS3
DEPTHINDEX_ASKS4              = constants.DEPTHINDEX_ASKS4
DEPTHINDEX_ASKS5              = constants.DEPTHINDEX_ASKS5
DEPTHINDEX_CLOSED             = constants.DEPTHINDEX_CLOSED
DEPTHINDEX_SOURCE             = constants.DEPTHINDEX_SOURCE
ATINDEX_OPENTIME              = constants.ATINDEX_OPENTIME
ATINDEX_CLOSETIME             = constants.ATINDEX_CLOSETIME
ATINDEX_QUANTITYBUY           = constants.ATINDEX_QUANTITYBUY
ATINDEX_QUANTITYSELL          = constants.ATINDEX_QUANTITYSELL
ATINDEX_NTRADESBUY            = constants.ATINDEX_NTRADESBUY
ATINDEX_NTRADESSELL           = constants.ATINDEX_NTRADESSELL
ATINDEX_NOTIONALBUY           = constants.ATINDEX_NOTIONALBUY
ATINDEX_NOTIONALSELL          = constants.ATINDEX_NOTIONALSELL
ATINDEX_CLOSED                = constants.ATINDEX_CLOSED
ATINDEX_SOURCE                = constants.ATINDEX_SOURCE
METRICINDEX_OPENTIME          = constants.METRICINDEX_OPENTIME
METRICINDEX_CLOSETIME         = constants.METRICINDEX_CLOSETIME
METRICINDEX_OPENINTEREST      = constants.METRICINDEX_OPENINTEREST
METRICINDEX_OPENINTERESTVALUE = constants.METRICINDEX_OPENINTERESTVALUE
METRICINDEX_LONGSHORTRATIO    = constants.METRICINDEX_LONGSHORTRATIO
METRICINDEX_CLOSED            = constants.METRICINDEX_CLOSED
METRICINDEX_SOURCE            = constants.METRICINDEX_SOURCE
COMMONDATAINDEXES = constants.COMMONDATAINDEXES

KLINE_INTERVAL_ID_1m  = constants.KLINE_INTERVAL_ID_1m
KLINE_INTERVAL_ID_3m  = constants.KLINE_INTERVAL_ID_3m
KLINE_INTERVAL_ID_5m  = constants.KLINE_INTERVAL_ID_5m
KLINE_INTERVAL_ID_15m = constants.KLINE_INTERVAL_ID_15m
KLINE_INTERVAL_ID_30m = constants.KLINE_INTERVAL_ID_30m
KLINE_INTERVAL_ID_1h  = constants.KLINE_INTERVAL_ID_1h
KLINE_INTERVAL_ID_2h  = constants.KLINE_INTERVAL_ID_2h
KLINE_INTERVAL_ID_4h  = constants.KLINE_INTERVAL_ID_4h
KLINE_INTERVAL_ID_6h  = constants.KLINE_INTERVAL_ID_6h
KLINE_INTERVAL_ID_8h  = constants.KLINE_INTERVAL_ID_8h
KLINE_INTERVAL_ID_12h = constants.KLINE_INTERVAL_ID_12h
KLINE_INTERVAL_ID_1d  = constants.KLINE_INTERVAL_ID_1d
KLINE_INTERVAL_ID_3d  = constants.KLINE_INTERVAL_ID_3d
KLINE_INTERVAL_ID_1W  = constants.KLINE_INTERVAL_ID_1W
KLINE_INTERVAL_ID_1M  = constants.KLINE_INTERVAL_ID_1M
KLINTERVAL   = constants.KLINTERVAL
KLINTERVAL_S = constants.KLINTERVAL_S

DUMMYFRAMES = constants.DUMMYFRAMES

#Internal Constants
_FORMATTEDDATATYPE_NOSAVE = (FORMATTEDDATATYPE_DUMMY, FORMATTEDDATATYPE_INCOMPLETE)
_PERIODICPROCESSINTERVAL_NS = 100e6
_STREAMDATASAVEINTERVAL_S   = 5
_FETCHPAUSETHRESHOLD        = 14400
_FETCHSAVECHUNKSIZE         = 10000
_FETCHSPEEDNSAMPLES         = 100

_MARKETDATA_ANNOUNCEMENT_KEYS = {'contractType',
                                 'precisions', 
                                 'baseAsset', 
                                 'quoteAsset', 
                                 'kline_firstOpenTS', 
                                 'depth_firstOpenTS', 
                                 'aggTrade_firstOpenTS', 
                                 'metric_firstOpenTS', 
                                 'klines_availableRanges', 
                                 'depths_availableRanges', 
                                 'aggTrades_availableRanges', 
                                 'metrics_availableRanges', 
                                 'klines_dummyRanges', 
                                 'depths_dummyRanges', 
                                 'aggTrades_dummyRanges', 
                                 'metrics_dummyRanges', 
                                 'collecting',
                                 'info_server'}

PGQUERY_READFROMDB = reader.PGQUERY_READFROMDB

PGQUERY_FETCHSAVE_DATA = {'kline':    """INSERT INTO klines (time, symbol, t_open, t_close, p_open, p_high, p_low, p_close, ntrades, v, q, v_tb, q_tb, ktype)
                                         VALUES %s
                                      """,
                          'depth':    """INSERT INTO depths (time, symbol, t_open, t_close, bids5, bids4, bids3, bids2, bids1, bids0, asks0, asks1, asks2, asks3, asks4, asks5, dtype)
                                         VALUES %s
                                      """,
                          'aggTrade': """INSERT INTO aggTrades (time, symbol, t_open, t_close, quantity_buy, quantity_sell, ntrades_buy, ntrades_sell, notional_buy, notional_sell, attype)
                                         VALUES %s
                                      """,
                          'metric':   """INSERT INTO metrics (time, symbol, t_open, t_close, open_interest, open_interest_value, long_short_ratio, mtype)
                                         VALUES %s
                                      """}
PGTEMPLATE_FETCHSAVE_DATA = {'kline':    "(to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                             'depth':    "(to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                             'aggTrade': "(to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                             'metric':   "(to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s)"}
PGQUERY_FETCHSAVE_ARANGES = {'kline':    "UPDATE descriptors SET klines_availableranges = %s::jsonb WHERE symbol = %s",
                             'depth':    "UPDATE descriptors SET depths_availableranges = %s::jsonb WHERE symbol = %s",
                             'aggTrade': "UPDATE descriptors SET aggTrades_availableranges = %s::jsonb WHERE symbol = %s",
                             'metric':   "UPDATE descriptors SET metrics_availableranges = %s::jsonb WHERE symbol = %s"}
PGQUERY_FETCHSAVE_DRANGES = {'kline':    "UPDATE descriptors SET klines_dummyranges = %s::jsonb WHERE symbol = %s",
                             'depth':    "UPDATE descriptors SET depths_dummyranges = %s::jsonb WHERE symbol = %s",
                             'aggTrade': "UPDATE descriptors SET aggTrades_dummyranges = %s::jsonb WHERE symbol = %s",
                             'metric':   "UPDATE descriptors SET metrics_dummyranges = %s::jsonb WHERE symbol = %s"}
_STORAGEINSERT_PLAIN_MINROWS = 1000
_STORAGE_CONFLICT_QUERIES = {}
_STORAGE_INSERT_IGNORE = {target: query+' ON CONFLICT (time, symbol) DO NOTHING' for target, query in PGQUERY_FETCHSAVE_DATA.items()}
_STORAGE_ROW_TIME = itemgetter(0)
_STORAGE_TIME_BOUND_MAX = 2**53

def mergeRangeToRanges(ranges, range_new):
    if ranges is None: 
        return [range_new.copy(),]
    ranges_new = [rng.copy() for rng in ranges]
    ranges_new.append(range_new.copy())
    ranges_new.sort(key = lambda x: x[0])
    ranges_merged = []
    for nr in ranges_new:
        if not ranges_merged: 
            ranges_merged.append(nr)
        else:
            if ranges_merged[-1][1]+1 == nr[0]: ranges_merged[-1][1] = nr[1]
            else:                               ranges_merged.append(nr)
    return ranges_merged

def mergeRangesToRanges(ranges1, ranges2):
    ranges1 = ranges1 or []
    ranges2 = ranges2 or []
    ranges_new = sorted((r.copy() for r in ranges1+ranges2), key = lambda x: x[0])
    ranges_merged = []
    for nr in ranges_new:
        if not ranges_merged: 
            ranges_merged.append(nr)
        else:
            if ranges_merged[-1][1]+1 == nr[0]: ranges_merged[-1][1] = nr[1]
            else:                               ranges_merged.append(nr)
    return ranges_merged

def subtractRangeFromRanges(ranges, range_sub):
    if not ranges:
        return []
    ranges_new = []
    range2     = range_sub
    for range1 in ranges:
        classification = getRangesClassification(range1 = range1, range2 = range2)
        #[1]: No Overlap
        if classification in (0b0000, 0b1111):
            ranges_new.append(range1)
        #[2]: Overlap On The Left Of Range 1 And The Right Of Range 2
        elif classification == 0b1011:
            rBeg_new = range2[1]+1
            if rBeg_new <= range1[1]:
                ranges_new.append([rBeg_new, range1[1]])
        #[3]: Overlap On The Right Of Range 1 And The Left Of Range 2
        elif classification == 0b0010:
            rEnd_new = range2[0]-1
            if range1[0] <= rEnd_new:
                ranges_new.append([range1[0], rEnd_new])
        #[4]: Range 2 Is Completely Inside Of DR1
        elif classification == 0b0011:
            rLeft_beg  = range2[0]-1
            rRight_end = range2[1]+1
            if range1[0] <= rLeft_beg:
                ranges_new.append([range1[0], rLeft_beg])
            if rRight_end <= range1[1]:
                ranges_new.append([rRight_end, range1[1]])
    return ranges_new

def subtractRangesFromRanges(ranges1, ranges2):
    if not ranges1:
        return []
    if not ranges2:
        return ranges1
    ranges_new = ranges1
    for range2 in ranges2:
        ranges_new = subtractRangeFromRanges(ranges = ranges_new, range_sub = range2)
        if not ranges_new:
            break
    return ranges_new

"""
classification == 0b1111: DR2 completely outside on the left of DR1
classification == 0b1011: the right of DR2 and the left of DR1 overlapped
classification == 0b0011: DR2 completely inside of DR1
classification == 0b0010: the left of DR2 and the right of DR1 overlapped
classification == 0b0000: DR2 completely outside on the right of DR1
classification == 0b1010: DR1 completely inside of DR2
"""
def getRangesClassification(range1, range2):
    classification = 0b0000
    classification += 0b1000*(0 <  range1[0]-range2[0])
    classification += 0b0100*(0 <  range1[0]-range2[1])
    classification += 0b0010*(0 <= range1[1]-range2[0])
    classification += 0b0001*(0 <= range1[1]-range2[1])
    return classification

def checkNewRangeOverlap(ranges, range_new):
    grc = getRangesClassification
    return any(grc(bRange, range_new) not in (0b0000, 0b1111) for bRange in ranges)

class _WorkerTaskQueue(queue.Queue):
    def __init__(self, wakeEvent):
        super().__init__()
        self.__wakeEvent = wakeEvent

    def put(self, item, block = True, timeout = None):
        super().put(item, block = block, timeout = timeout)
        self.__wakeEvent.set()


class _StorageChunks(list):
    def __init__(self):
        super().__init__()
        self.details = {}


class Worker:
    def __init__(self, path_project, dmConfig, ipcA, portNumber, recipientProcesses = None):
        #[1]: Base Parameters & Instances
        path_dbFolder = os.path.join(path_project, 'sys', 'data', 'common', 'market')
        self.__path_project  = path_project
        self.__path_dbFolder = path_dbFolder
        self.__dmConfig      = dmConfig
        self.__ipcA          = ipcA
        self.__recipients    = tuple(recipientProcesses or ())
        self.__baseSubscribers = set(name for name in self.__recipients if name == 'TRADEMANAGER' or name.startswith('ANALYZER'))
        self.initializationError = None

        #[2]: Task Data
        self.__marketData        = dict()
        self.__collectingSymbols = dict()
        self.__readCollectingSymbolsList()
        self.__fetchRequests = {'pending': {dataType: set()  for dataType in ('kline', 'depth', 'aggTrade', 'metric')},
                                'active':  {dataType: dict() for dataType in ('kline', 'depth', 'aggTrade', 'metric')},
                                'pauseRequested':     False,
                                'validBufferLength':  0,
                                'lastProcessTime_ns': None}
        self.__fetchStatus = {'lastFetched':               None,
                              'remainingRanges_kline':     None,
                              'remainingRanges_depth':     None,
                              'remainingRanges_aggTrade':  None,
                              'remainingRanges_metric':    None,
                              'fetchSpeed_kline':          None,
                              'fetchSpeed_depth':          None,
                              'fetchSpeed_aggTrade':       None,
                              'fetchSpeed_metric':         None,
                              'estimatedTimeOfCompletion': None}
        self.__initializeFetchDispatchState()
        self.__binanceFetchReady = False
        
        #[3]: Initial PRD Announcement
        for processName in self.__recipients:
            ipcA.sendPRDEDIT(targetProcess = processName, prdAddress = 'CURRENCIES', prdContent = dict())
        ipcA.sendPRDEDIT(targetProcess = 'GUI',        prdAddress = 'FETCHSTATUS',      prdContent = self.__fetchStatus.copy())
        ipcA.sendPRDEDIT(targetProcess = 'BINANCEAPI', prdAddress = 'STREAMINGSYMBOLS', prdContent = set(symbol for symbol, coll in self.__collectingSymbols.items() if coll['collectingStream']))

        #[4]: PostgreSQL Configuration
        self.__pg_config = {'dbname':   dmConfig['pg_dbName'],
                            'user':     dmConfig['pg_user'],
                            'password': dmConfig['pg_password'],
                            'port':     portNumber,
                            'host':     'localhost'}
        
        #[5]: FAR Handlers Setup
        ipcA.addFARHandler('registerCurrency',                    self.__far_registerCurrency,                    executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('onCurrencyInfoUpdate',                self.__far_onCurrencyInfoUpdate,                executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('onKlineStreamReceival',               self.__far_onKlineStreamReceival,               executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('onDepthStreamReceival',               self.__far_onDepthStreamReceival,               executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('onAggTradeStreamReceival',            self.__far_onAggTradeStreamReceival,            executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('onMetricStreamReceival',              self.__far_onMetricStreamReceival,              executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #BINANCEAPI
        ipcA.addFARHandler('probeMarketDataFetchDispatches',      self.__far_probeMarketDataFetchDispatches,      executionThread = _IPC_THREADTYPE_AT, immediateResponse = False)
        ipcA.addFARHandler('readMarketDBStatus',                  self.__far_readDBStatus,                        executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        ipcA.addFARHandler('setMarketDataCollection',             self.__far_setMarketDataCollection,             executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        ipcA.addFARHandler('compressMarketDB',                    self.__far_compressMarketDB,                    executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        ipcA.addFARHandler('resetMarketData',                     self.__far_resetMarketData,                     executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        ipcA.addFARHandler('refetchDummyMarketData',              self.__far_refetchDummyMarketData,              executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        ipcA.addFARHandler('loadDummyMarketDataFromLocalNetwork', self.__far_loadDummyMarketDataFromLocalNetwork, executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #GUI
        self.__marketDataFetchHandler = fetcher.MarketDataFetchHandler(ipcA             = ipcA,
                                                                        executionThread  = _IPC_THREADTYPE_AT,
                                                                        executorProvider = lambda: self.__taskPool,
                                                                        fetchFunction    = self.fetchMarketData,
                                                                        onError          = self.__onFetchError)
        ipcA.addFARHandler('registerCurrecnyInfoSubscription',    self.__far_registerCurrecnyInfoSubscription,    executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #COMMON
        ipcA.addFARHandler('unregisterCurrecnyInfoSubscription',  self.__far_unregisterCurrecnyInfoSubscription,  executionThread = _IPC_THREADTYPE_AT, immediateResponse = False) #COMMON
        ipcA.addFARHandler('cleanupAnalyzerSubscriptions',       self.__far_cleanupAnalyzerSubscriptions,       executionThread = _IPC_THREADTYPE_AT, immediateResponse = False)

        #[6]: Task Handling Setup
        #---[6-1]: Tasks Queue, Worker Thread, Task Pool, and PostgreSQL Pool
        self.__wThread            = threading.Thread(target = self.__processLoop, args = (), daemon = False)
        self.__taskPool           = ThreadPoolExecutor(max_workers=10, thread_name_prefix="apw_dm_market_tpool")
        self.__pgPool             = self.__getPGThreadedConnectionPool(minConn = 1, maxConn = 12)
        if self.__pgPool is None:
            self.__taskPool.shutdown(wait = True)
            raise RuntimeError('Live market database connection failed')

        #---[6-2]: Write-Designated Connection
        if self.__pgPool is not None:
            self.__pgConn_write = self.__pgPool.getconn()
            self.__pgConn_write.autocommit = False
            self.__pgCursor_write = self.__pgConn_write.cursor()
        else:
            self.__pgConn_write   = None
            self.__pgCursor_write = None

        #---[6-3]: Periodic Processes (Regularly Processed Functions Whenever Queue Empty Timeout Occurs)
        self.__periodicProcesses = {'saveStreamedData':  self.__pp_saveStreamedData,
                                    'saveFetchedData':   self.__pp_saveFetchedData,
                                    'sendFetchRequests': self.__pp_sendFetchRequests,
                                    'memoryDiagnostic': self.__pp_memoryDiagnostic}
        self.__periodicProcess_lastRun_ns            = 0
        self.__periodicProcess_lastStreamDataSaved_s = 0
        
        #---[6-4]: Queue-Based Task Handlers
        self.__taskHandlers = {'initialDBRead':                       self.__th_initialDBRead,
                               'setMarketDataCollection':             self.__th_setMarketDataCollection,
                               'registerCurrency':                    self.__th_registerCurrency,
                               'onCurrencyInfoUpdate':                self.__th_onCurrencyInfoUpdate,
                               'saveFirstOpenTS':                     self.__th_saveFirstOpenTS,
                               'saveDataFetchResult':                 self.__th_saveDataFetchResult,
                               'onDataStreamReceival':                self.__th_onDataStreamReceival,
                               'compressDB':                          self.__th_compressDB,
                               'resetMarketData':                     self.__th_resetMarketData,
                               'refetchDummyMarketData':              self.__th_refetchDummyMarketData,
                               'loadDummyMarketDataFromLocalNetwork': self.__th_loadDummyMarketDataFromLocalNetwork,
                               'registerCurrencyInfoSubscription':    self.__th_registerCurrencyInfoSubscription,
                               'unregisterCurrencyInfoSubscription':  self.__th_unregisterCurrencyInfoSubscription,
                               'cleanupAnalyzerSubscriptions':       self.__th_cleanupAnalyzerSubscriptions}
        
        #[7]: Initial Task Completion Flag
        self.__initialTaskComplete = False

    #Configuration ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __readCollectingSymbolsList(self):
        #[1]: Configuration File Read
        try:
            config_dir = os.path.join(self.__path_project, 'sys', 'configs', 'live', 'core', 'dmConfig_cSymbols.config')
            with open(config_dir, 'r') as f:
                config_loaded = json.load(f)
        except: 
            config_loaded = dict()
        #[2]: Contents Verification
        config_valid = dict()
        if isinstance(config_loaded, dict):
            for symbol, val in config_loaded.items():
                if not isinstance(val, dict):
                    continue
                collStrm = val.get('collectingStream',     False)
                collHist = val.get('collectingHistorical', False)
                if not collStrm and collHist:
                    collHist = False
                config_valid[symbol] = {'collectingStream':     collStrm,
                                        'collectingHistorical': collHist}
        #[3]: Update and save the configuration
        self.__collectingSymbols = config_valid
        self.__saveCollectingSymbolsList()

    def __saveCollectingSymbolsList(self):
        #[1]: Formatting
        config = self.__collectingSymbols

        #[2]: Save the reformatted configuration file
        config_dir = os.path.join(self.__path_project, 'sys', 'configs', 'live', 'core', 'dmConfig_cSymbols.config')
        try:
            with open(config_dir, 'w') as f:
                json.dump(config, f, indent=4)
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting to Save Data Manager Market Data Configuration. User Attention Strongly Advised"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}\n"),
                          logType = 'Error', 
                          color   = 'light_red')
    #Configuration END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #System -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __getPGThreadedConnectionPool(self, minConn, maxConn):
        nAttempts     = 0
        nAttempts_max = 5
        while nAttempts < nAttempts_max:
            try:
                pgPool = ThreadedConnectionPool(minconn = minConn, maxconn = maxConn, **self.__pg_config)
                reader._diagnostic('market_db_connections', stage = 'write_pool')
                reader._incident('market_db_failure', recovered = True, stage = 'connection')
                return pgPool
            except Exception as e:
                reader._storageError(e, 'connection')
                print(termcolor.colored((f"    * PostgreSQL Connection Attempt Failed [Attmpt: {nAttempts+1} / {nAttempts_max}].\n"
                                        f"      * Error:          {e}\n"
                                        f"      * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                                        'light_red'))
                nAttempts += 1
                time.sleep(10)
        return None
    
    def __processLoop(self):
        #[1]: Instances
        tQueue_priority      = self.__taskQueue_priority
        tQueue               = self.__taskQueue
        tHandlers            = self.__taskHandlers
        runPeriodicProcesses = self.runPeriodicProcesses
        logger               = self.__logger
        dataQueues           = (self.__taskQueue_stream, self.__taskQueue_fetch)
        nextDataQueue        = 0
        wakeEvent            = self.__taskWakeEvent
        periodicDeadline_ns  = self.__periodicProcess_lastRun_ns+_PERIODICPROCESSINTERVAL_NS
        streamGraceUntil_ns  = 0
        
        #[2]: Task Handling Loop
        while True:
            wakeEvent.clear()
            #[2-1]: Handling Attempt
            task = None
            try:
                #[2-1-1]: Task (Priority Queue First)
                try:
                    task = tQueue_priority.get_nowait()
                except queue.Empty:
                    try:
                        task = tQueue.get_nowait()
                    except queue.Empty:
                        try:
                            task = dataQueues[nextDataQueue].get_nowait()
                            nextDataQueue = 1-nextDataQueue
                        except queue.Empty:
                            task = dataQueues[1-nextDataQueue].get_nowait()
                #[2-1-2]: Termination Check
                if task is None:
                    self.__shuttingDown = True
                    self.__fetchRequests.get('recovery', {}).clear()
                    self.__fetchRequests.get('recoveryQueue', []).clear()
                    continue
                #[2-1-3]: Task Handling
                tHandlers[task['type']](task = task)
            #[2-2]: Empty Queue
            except queue.Empty:
                if self.__shuttingDown:
                    break
                wait_s = max(0, (periodicDeadline_ns-time.perf_counter_ns())/1e9)
                wakeEvent.wait(wait_s)
                continue
            #[2-3]: Exception Handling
            except Exception as e: 
                if task is not None and task['type'] == 'initialDBRead':
                    self.initializationError = e
                logger(message = (f"An Unexpected Error Occurred While Attempting To Handle A Task\n"
                                  f" * Error:          {e}\n"
                                  f" * Detailed Trace: {traceback.format_exc()}"),
                       logType = 'Error', 
                       color   = 'light_red')
            #[2-4]: Periodic Process
            finally:
                now_ns = time.perf_counter_ns()
                if periodicDeadline_ns <= now_ns and not (now_ns < streamGraceUntil_ns and
                        not self.__shuttingDown and not self.__taskQueue_stream.empty()):
                    runPeriodicProcesses()
                    periodicDeadline_ns = max(now_ns, self.__periodicProcess_lastRun_ns)+_PERIODICPROCESSINTERVAL_NS
                    finished_ns = time.perf_counter_ns()
                    # After a slow save, briefly service the normal queue order
                    # before another overdue save while streams are waiting.
                    if (_PERIODICPROCESSINTERVAL_NS <= finished_ns-now_ns and
                            periodicDeadline_ns <= finished_ns and not self.__shuttingDown and
                            not self.__taskQueue_stream.empty()):
                        streamGraceUntil_ns = finished_ns+2000000
        
        #[3]: Finish Producers Before Draining Their Final Save Tasks
        self.__fetchRequests.get('recovery', {}).clear()
        self.__fetchRequests.get('recoveryQueue', []).clear()
        self.__taskPool.shutdown(wait=True)
        for pendingQueue in (tQueue_priority, tQueue, *dataQueues):
            while not pendingQueue.empty():
                task = pendingQueue.get_nowait()
                if task is not None:
                    try:
                        tHandlers[task['type']](task = task)
                    except Exception as e:
                        self.__shutdownError = e
                        logger(message = f'Market Shutdown Task Failed: {e}\n{traceback.format_exc()}', logType = 'Error', color = 'light_red')
        self.__finalStorageDrain = True
        self.__periodicProcess_lastStreamDataSaved_s = 0
        runPeriodicProcesses(ignoreTimer = True)
        before = self.__pendingFetchRows()
        while before:
            self.__pp_saveFetchedData()
            after = self.__pendingFetchRows()
            if after >= before:
                self.__shutdownError = RuntimeError(f'Market shutdown retained {before} unsaved fetched rows')
                break
            before = after
        self.__finalStorageDrain = False
        if any(state[f'_stream_{target}s']['ranges'] for state in self.__marketData.values()
               for target in ('kline', 'depth', 'aggTrade', 'metric')):
            self.__shutdownError = RuntimeError('Market shutdown retained unsaved streamed ranges')
        self.__logShutdownStorage()
        if self.__shutdownError is not None:
            logger(message = f'Market Shutdown Incomplete: {self.__shutdownError}', logType = 'Error', color = 'light_red')

        #[4]: Database Connections Close
        if self.__pgCursor_write is not None:
            self.__pgCursor_write.close()
        if self.__pgConn_write is not None:
            self.__pgPool.putconn(self.__pgConn_write)
        self.__pgPool.closeall()

    def __initializeFetchDispatchState(self):
        self.__taskWakeEvent = threading.Event()
        self.__taskQueue_priority = _WorkerTaskQueue(self.__taskWakeEvent)
        self.__taskQueue          = _WorkerTaskQueue(self.__taskWakeEvent)
        self.__taskQueue_fetch    = _WorkerTaskQueue(self.__taskWakeEvent)
        self.__taskQueue_stream   = _WorkerTaskQueue(self.__taskWakeEvent)
        self.__fetchFlowLock    = threading.RLock()
        self.__fetchRequests['queuedRows'] = 0
        self.__fetchRequests['bufferedRows'] = self.__fetchRequests['validBufferLength']
        self.__lastFetchDispatchID = 0
        self.__shuttingDown = False
        self.__shutdownError = None

    def __pendingFetchRows(self):
        return sum(len(buffer['data']) for state in self.__marketData.values()
                   for name, buffer in state.items() if name.startswith('_fetch_') and isinstance(buffer, dict) and 'data' in buffer)

    def __isSavableMarketRow(self, target, row):
        source = row[COMMONDATAINDEXES['source'][target]]
        return source not in _FORMATTEDDATATYPE_NOSAVE or (target == 'metric' and source == FORMATTEDDATATYPE_INCOMPLETE and any(value is not None for value in row[2:5]))

    def __updateFetchFlowControl(self, allowResume = True):
        with self.__fetchFlowLock:
            self.__updateFetchFlowControl_locked(allowResume)

    def __updateFetchFlowControl_locked(self, allowResume = True):
        fReqs = self.__fetchRequests
        nRows = fReqs['queuedRows']+fReqs['bufferedRows']
        reader._diagnostic('market_db_queue_rows', nRows, stage = 'fetch')
        pause = self.__shuttingDown or _FETCHPAUSETHRESHOLD <= nRows
        if fReqs['pauseRequested'] and _FETCHPAUSETHRESHOLD//2 < nRows:
            pause = True
        if pause == fReqs['pauseRequested'] or (not pause and not allowResume):
            return
        self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI',
                            functionID = 'pauseMarketDataFetch' if pause else 'continueMarketDataFetch',
                            functionParams = None, farrHandler = None)
        fReqs['pauseRequested'] = pause
        self.__logger(message = f'History Fetch {"Paused" if pause else "Resumed"}: queued={fReqs["queuedRows"]}, buffered={fReqs["bufferedRows"]}',
                      logType = 'Update', color = 'light_green')

    def __far_probeMarketDataFetchDispatches(self, requester, dispatchIDs):
        if requester != 'BINANCEAPI':
            return
        with self.__fetchFlowLock:
            received = [dispatchID for dispatchID in dispatchIDs if dispatchID <= self.__lastFetchDispatchID]
        if received:
            self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI', functionID = 'acknowledgeMarketDataFetch',
                                functionParams = {'dispatchIDs': received}, farrHandler = None)

    def __yieldStreamTask(self):
        # Between committed save units only; control/shutdown work keeps priority.
        if self.__shuttingDown or not self.__taskQueue_priority.empty() or not self.__taskQueue.empty():
            return
        pending = self.__taskQueue_stream
        try:
            task = pending.get_nowait()
        except queue.Empty:
            return
        try:
            if task is not None:
                self.__taskHandlers[task['type']](task=task)
                return
        except Exception:
            # Restore the head on failure, rather than losing or reordering work.
            with pending.mutex:
                pending.queue.appendleft(task)
                pending.not_empty.notify()
            self.__taskWakeEvent.set()
            raise
        with pending.mutex:
            pending.queue.appendleft(task)
            pending.not_empty.notify()
        self.__taskWakeEvent.set()

    def runPeriodicProcesses(self, ignoreTimer = False):
        t_current_ns = time.perf_counter_ns()
        if not ignoreTimer:
            if t_current_ns-self.__periodicProcess_lastRun_ns < _PERIODICPROCESSINTERVAL_NS:
                return
        try:
            for name, pProcess in self.__periodicProcesses.items():
                if self.__shuttingDown and name == 'sendFetchRequests':
                    continue
                if name == 'saveFetchedData':
                    self.__yieldStreamTask()
                pProcess()
            self.__periodicProcess_lastRun_ns = t_current_ns
        except Exception as e: 
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting Perform Periodic Processes\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')

    def start(self):
        #[1]: Initial DB Read Task
        task = {'type':      'initialDBRead',
                'requester': None,
                'requestID': None,
                'params':    None}
        self.__taskQueue.put(task)

        #[2]: Task Handler Thread Start
        self.__wThread.start()

    def terminate(self):
        self.__shuttingDown = True
        self.__fetchRequests.get('recovery', {}).clear()
        self.__fetchRequests.get('recoveryQueue', []).clear()
        self.__taskWakeEvent.set()
        self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI', functionID = 'pauseMarketDataFetch',
                            functionParams = None, farrHandler = None)
        if self.__wThread.is_alive():
            self.__wThread.join()
        elif self.__wThread.ident is None:
            self.__taskPool.shutdown(wait = True)
            self.__pgCursor_write.close()
            self.__pgPool.putconn(self.__pgConn_write)
            self.__pgPool.closeall()
        if self.__shutdownError is not None:
            raise RuntimeError(f'Live market shutdown incomplete: {self.__shutdownError}') from self.__shutdownError

    def __logger(self, message, logType, color):
        if logType != 'Diagnostic' and not self.__dmConfig[f'print_{logType}']:
            return
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        msg      = f"[DATAMANAGER-MARKETDATAWORKER-{time_str}] {message}"
        print(termcolor.colored(msg, color))
    
    def initialTaskComplete(self):
        return self.__initialTaskComplete
    #System END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #Periodic Processes -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __recordShutdownStorage(self, kind, event, error = None):
        if error is not None:
            reader._storageError(error, kind)
        elif event == 'committed':
            reader._incident('market_db_failure', recovered = True, stage = kind)
        if not getattr(self, '_Worker__shuttingDown', False):
            return
        try:
            diagnostics = getattr(self, '_Worker__shutdownStorageDiagnostics', None)
            if diagnostics is None:
                diagnostics = {}
                self.__shutdownStorageDiagnostics = diagnostics
            state = diagnostics.setdefault(kind, {})
            if not state:
                state['rowsBefore'] = self.__pendingFetchRows() if kind == 'fetch' else sum(
                    len(item[f'_stream_{target}s'][f'{target}s']) for item in self.__marketData.values()
                    for target in ('kline', 'depth', 'aggTrade', 'metric'))
            state[event] = state.get(event, 0)+1
            if error is not None:
                state['lastError'] = type(error).__name__
                state['sqlstate'] = getattr(error, 'pgcode', None)
        except Exception:
            pass

    def __logShutdownStorage(self, kind = None):
        if not getattr(self, '_Worker__shuttingDown', False):
            return
        if kind is None:
            for selected in ('fetch', 'stream'):
                self.__logShutdownStorage(selected)
            return
        try:
            for kind in (kind,):
                total, buffers, sample = 0, 0, []
                for symbol, state in self.__marketData.items():
                    for target in ('kline', 'depth', 'aggTrade', 'metric'):
                        for subtype in (('fill', 'refetch', 'import') if kind == 'fetch' else ('stream',)):
                            buffer = state[f'_fetch_{target}s_{subtype}'] if kind == 'fetch' else state[f'_stream_{target}s']
                            rows = buffer['data'] if kind == 'fetch' else buffer[f'{target}s']
                            ranges = buffer['availableRanges'] if kind == 'fetch' else buffer['ranges']
                            if not rows and not ranges:
                                continue
                            total += len(rows)
                            buffers += 1
                            if len(sample) >= 16:
                                continue
                            sources, valid, checked, low, high = {}, 0, 0, None, None
                            for begin, end in ((0, min(16, len(rows))), (max(16, len(rows)-16), len(rows))):
                                for index in range(begin, end):
                                    row = rows[index]
                                    source = row[COMMONDATAINDEXES['source'][target]]
                                    sources[source] = sources.get(source, 0)+1
                                    valid += self.__isSavableMarketRow(target, row)
                                    checked += 1
                                    low = row[0] if low is None else min(low, row[0])
                                    high = row[1] if high is None else max(high, row[1])
                            sample.append({'symbol': symbol, 'target': target, 'buffer': subtype, 'rows': len(rows),
                                'sampleRows': checked, 'sampleMinTS': low, 'sampleMaxTS': high,
                                'sampleValid': valid, 'sampleSources': sources, 'rangeCount': len(ranges or ()),
                                'firstRange': ranges[0] if ranges else None, 'lastRange': ranges[-1] if ranges else None})
                self.__logger(message=f'Market Shutdown Storage: pid={os.getpid()}, kind={kind}, '
                    f'events={getattr(self, "_Worker__shutdownStorageDiagnostics", {}).get(kind, {})}, '
                    f'remainingRows={total}, remainingBuffers={buffers}, sampleLimit=16x32, sample={sample}',
                    logType='Diagnostic', color='light_cyan')
        except Exception as error:
            try:
                self.__logger(message=f'Market Shutdown Storage: pid={os.getpid()}, kind={kind}, diagnosticUnavailable={type(error).__name__}',
                              logType='Diagnostic', color='light_cyan')
            except Exception:
                pass

    def __pp_memoryDiagnostic(self):
        now = time.perf_counter()
        if now-getattr(self, '_Worker__lastMemoryDiagnostic', float('-inf')) < 30:
            return
        self.__lastMemoryDiagnostic = now
        try:
            rss, vms = None, None
            try:
                process = getattr(self, '_Worker__diagnosticProcess', None)
                if process is None:
                    import psutil
                    process = psutil.Process(os.getpid())
                    self.__diagnosticProcess = process
                memory = process.memory_info()
                rss, vms = memory.rss, memory.vms
            except Exception:
                pass
            sizes = {}
            for name in ('priority', 'normal', 'stream', 'fetch'):
                try:
                    attribute = '_Worker__taskQueue'+('' if name == 'normal' else '_'+name)
                    sizes[name] = getattr(self, attribute).qsize()
                except Exception:
                    sizes[name] = None
            requests = self.__fetchRequests
            targets = ('kline', 'depth', 'aggTrade', 'metric')
            lastFetched = getattr(self, '_Worker__fetchStatus', {}).get('lastFetched')
            lastSaved = requests.get('lastProcessTime_ns')
            self.__logger(message=(f'Market Worker Memory: pid={os.getpid()}, rssBytes={rss}, vmsBytes={vms}, '
                f'queuedRows={requests.get("queuedRows")}, bufferedRows={requests.get("bufferedRows")}, '
                f'validRows={requests.get("validBufferLength")}, pause={requests.get("pauseRequested")}, '
                f'active={tuple(len(requests.get("active", {}).get(target, ())) for target in targets)}, '
                f'pending={tuple(len(requests.get("pending", {}).get(target, ())) for target in targets)}, '
                f'recoveries={len(requests.get("recovery", ()))}, recoveryHeap={len(requests.get("recoveryQueue", ()))}, '
                f'taskQueues={sizes}, lastDispatchID={getattr(self, "_Worker__lastFetchDispatchID", None)}, '
                f'fetchSpeeds={tuple(getattr(self, "_Worker__fetchStatus", {}).get("fetchSpeed_"+target) for target in targets)}, '
                f'fetchAge_s={round(time.time()-lastFetched[2], 1) if lastFetched else None}, '
                f'saveAge_s={round((time.perf_counter_ns()-lastSaved)/1e9, 1) if lastSaved is not None else None}'),
                logType='Diagnostic', color='light_cyan')
        except Exception:
            pass

    def __mergeStorageRanges(self, ranges1, ranges2):
        ranges = sorted((list(r) for r in (ranges1 or [])+(ranges2 or [])), key=lambda r: r[0])
        merged = []
        for start, end in ranges:
            if merged and start <= merged[-1][1]+1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged or None

    def __prepareStorageRows(self, target, rows):
        unique = {}
        conflicts = 0
        for row in rows:
            key = (row[0], row[1])
            previous = unique.get(key)
            if previous is None:
                unique[key] = row
                continue
            if target == 'metric':
                conflicts += any(a is not None and b is not None and a != b for a, b in zip(previous[4:7], row[4:7]))
                merged = list(previous)
                for index in range(4, 7):
                    if merged[index] is None:
                        merged[index] = row[index]
                if all(value is not None for value in merged[4:7]) and merged[-1] in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_INCOMPLETE):
                    merged[-1] = row[-1] if row[-1] not in (FORMATTEDDATATYPE_EMPTY, FORMATTEDDATATYPE_INCOMPLETE) else FORMATTEDDATATYPE_FETCHED
                elif any(value is not None for value in merged[4:7]) and any(value is None for value in merged[4:7]):
                    merged[-1] = FORMATTEDDATATYPE_INCOMPLETE
                unique[key] = tuple(merged)
            else:
                conflicts += any(a is not None and b is not None and a != b for a, b in zip(previous[2:-1], row[2:-1]))
                if previous[-1] == FORMATTEDDATATYPE_EMPTY:
                    merged = [a if a is not None else b for a, b in zip(previous, row)]
                    merged[-1] = row[-1]
                    unique[key] = tuple(merged)
        reader._diagnostic('market_db_duplicate_rows', len(rows)-len(unique), stage = target)
        if conflicts:
            reader._diagnostic('market_db_conflicting_rows', conflicts, stage = target)
            self.__logger(message=f"Preserved Existing {target} Values For {conflicts} Conflicting Duplicate Rows In Save Batch",
                          logType='Warning', color='light_yellow')
        return list(unique.values())

    def __storageConflictQueries(self, target):
        cached = _STORAGE_CONFLICT_QUERIES.get(target)
        if cached is not None:
            return cached
        columns = PGQUERY_FETCHSAVE_DATA[target].split('(', 1)[1].split(')', 1)[0].strip()
        names = [name.strip() for name in columns.split(',')]
        table = f'{target}s'.lower()
        source = names[-1]
        insert = _STORAGE_INSERT_IGNORE[target]
        assignments = ', '.join(f'{name}=COALESCE({table}.{name}, EXCLUDED.{name})' for name in names[2:-1])
        changed = ' OR '.join(f'({table}.{name} IS NULL AND EXCLUDED.{name} IS NOT NULL)' for name in names[2:-1])
        if target == 'metric':
            complete = ' AND '.join(f'COALESCE(metrics.{name}, EXCLUDED.{name}) IS NOT NULL' for name in names[4:7])
            partial = '('+' OR '.join(f'COALESCE(metrics.{name}, EXCLUDED.{name}) IS NOT NULL' for name in names[4:7])+') AND NOT ('+complete+')'
            source_update = (f'CASE WHEN {partial} THEN {FORMATTEDDATATYPE_INCOMPLETE} '
                             f'WHEN metrics.mtype IN ({FORMATTEDDATATYPE_EMPTY},{FORMATTEDDATATYPE_INCOMPLETE}) AND {complete} '
                             f'THEN CASE WHEN EXCLUDED.mtype IN ({FORMATTEDDATATYPE_EMPTY},{FORMATTEDDATATYPE_INCOMPLETE}) '
                             f'THEN {FORMATTEDDATATYPE_FETCHED} ELSE EXCLUDED.mtype END ELSE metrics.mtype END')
            condition = '('+changed+f') OR (metrics.mtype IN ({FORMATTEDDATATYPE_EMPTY},{FORMATTEDDATATYPE_INCOMPLETE}) AND {complete})'
        else:
            source_update = (f'CASE WHEN EXCLUDED.{source} NOT IN ({FORMATTEDDATATYPE_EMPTY},{FORMATTEDDATATYPE_DUMMY},{FORMATTEDDATATYPE_INCOMPLETE}) '
                             f'THEN EXCLUDED.{source} ELSE {table}.{source} END')
            condition = f'{table}.{source}={FORMATTEDDATATYPE_EMPTY} AND (('+changed+f') OR EXCLUDED.{source}<>{FORMATTEDDATATYPE_EMPTY})'
        repair = (PGQUERY_FETCHSAVE_DATA[target] + ' ON CONFLICT (time, symbol) DO UPDATE SET '+assignments+
                  f', {source}='+source_update+' WHERE '+condition)
        fields = names[2:-1] if target != 'metric' else names[4:7]
        differences = ' OR '.join(f'(stored.{name} IS NOT NULL AND incoming.{name} IS NOT NULL AND stored.{name} IS DISTINCT FROM incoming.{name})'
                                  for name in fields)
        diagnostic = (f'SELECT count(*) FROM {table} stored JOIN (VALUES %s) incoming({columns}) '
                      'ON stored.time=incoming.time AND stored.symbol=incoming.symbol WHERE ('+differences+')')
        # A VALUES column containing only NULL resolves to TEXT without an
        # explicit type, including inside UNION; keep diagnostics schema-typed.
        diagnostic_types = {'symbol': 'text', 't_open': 'bigint', 't_close': 'bigint',
                            'ntrades': 'integer', 'ntrades_buy': 'integer', 'ntrades_sell': 'integer', source: 'integer'}
        diagnostic_template = '('+', '.join('to_timestamp(%s)' if name == 'time' else
                                              '%s::'+diagnostic_types.get(name, 'double precision') for name in names)+')'
        cached = (insert, repair, diagnostic, diagnostic_template)
        _STORAGE_CONFLICT_QUERIES[target] = cached
        return cached

    def __storageTimeBoundedQuery(self, query, column, rows):
        timestamps = list(map(_STORAGE_ROW_TIME, rows))
        try:
            first, last = min(timestamps), max(timestamps)
        except TypeError:
            first = last = None
        # Normal Unix integers need no float conversion or SQL adapter objects.
        if (type(first) is int and type(last) is int and
                -_STORAGE_TIME_BOUND_MAX <= first <= last <= _STORAGE_TIME_BOUND_MAX):
            return query+f' AND {column} BETWEEN to_timestamp({first}) AND to_timestamp({last})'
        # Retain the original values for fractional or other numeric inputs.
        first, last = min(timestamps, key=float), max(timestamps, key=float)
        return sql.SQL(query+' AND '+column+' BETWEEN to_timestamp({}) AND to_timestamp({})').format(
            sql.Literal(first), sql.Literal(last))

    def __storageReadPages(self, rows):
        timestamps = list(map(_STORAGE_ROW_TIME, rows))
        if len(timestamps) < 2 or any(type(value) is not int or
                not -_STORAGE_TIME_BOUND_MAX <= value <= _STORAGE_TIME_BOUND_MAX for value in timestamps):
            return (rows,)
        # Dense pages keep their original SELECT; sort only when a week-sized
        # gap is possible, and split at every actual gap larger than a week.
        if max(timestamps)-min(timestamps) <= 7*86400:
            return (rows,)
        ordered = sorted(set(timestamps))
        pages = [[]]
        groups = {}
        previous = ordered[0]
        for timestamp in ordered:
            if timestamp-previous > 7*86400:
                pages.append([])
            groups[timestamp] = len(pages)-1
            previous = timestamp
        if len(pages) == 1:
            return (rows,)
        for row in rows:
            pages[groups[row[0]]].append(row)
        return tuple(pages)

    def __storageMetricTimeBoundedQuery(self, query, column, rows, pages = None):
        if pages is None:
            pages = self.__storageReadPages(rows)
        if len(pages) == 1:
            return self.__storageTimeBoundedQuery(query, column, pages[0])
        # Split pages contain only validated safe integers; keep one VALUES join.
        prefix, separator, suffix = query.partition('FROM metrics ')
        if not separator or not suffix.startswith(column.partition('.')[0]+' JOIN '):
            raise ValueError('Metric storage query is missing its expected table join')
        columns = 'time,symbol,open_interest,open_interest_value,long_short_ratio'
        if column == 'm.time':
            columns += ',t_open,t_close,mtype'
        selects = []
        for page in pages:
            timestamps = list(map(_STORAGE_ROW_TIME, page))
            first, last = min(timestamps), max(timestamps)
            select = f'SELECT {columns} FROM metrics WHERE time'
            if first == last:
                select += f'=to_timestamp({first})'
            else:
                select += f' BETWEEN to_timestamp({first}) AND to_timestamp({last})'
            selects.append(select)
        return prefix+'FROM ('+' UNION ALL '.join(selects)+') '+suffix

    def __storageMetricPointReadQuery(self, condition, rows, pages = None):
        if pages is None:
            pages = self.__storageReadPages(rows)
        if len(pages) < 2 or any(type(row[1]) is not str for row in rows):
            return None
        if len({(row[0], row[1]) for row in rows}) != len(rows):
            return None
        selects = []
        symbols = []
        for page in pages:
            timestamp = page[0][0]
            if any(row[0] != timestamp for row in page):
                return None
            selects.append('SELECT symbol,t_open,t_close,mtype,open_interest,open_interest_value,long_short_ratio '
                           f'FROM metrics WHERE time=to_timestamp({timestamp}) AND symbol IN %s')
            symbols.append(tuple(row[1] for row in page))
        return ('SELECT m.symbol,m.t_open,m.t_close FROM ('+' UNION ALL '.join(selects)+') m WHERE '+condition,
                tuple(symbols))

    def __storageDiagnosticCount(self, pgCursor, target, diagnostic, diagnostic_template, page):
        bounded_query = self.__storageMetricTimeBoundedQuery if target == 'metric' else self.__storageTimeBoundedQuery
        diagnostic_bounded = bounded_query(diagnostic, 'stored.time', page)
        execute_values(cur=pgCursor, sql=diagnostic_bounded, argslist=page,
                       template=diagnostic_template, page_size=1000)
        return pgCursor.fetchone()[0]

    def __beginStorageDiagnostics(self):
        try:
            self.__diagnosticDMLRows = {} if reader.diagnostics.enabled() else None
        except Exception:
            self.__diagnosticDMLRows = None

    def __recordStorageDML(self, target, count):
        try:
            counters = getattr(self, '_Worker__diagnosticDMLRows', None)
            if counters is not None:
                previous = counters.get(target, 0)
                counters[target] = (previous+count if previous is not None and type(count) is int and count >= 0 else None)
        except Exception:
            pass

    def __reportStorageCommit(self, stage, data, started):
        try:
            if not reader.diagnostics.enabled():
                return
            elapsed = max(0, time.perf_counter()-started)
            rows = sum(len(batch) for batch in data.values())
            reader._storageCommitted(stage, rows, elapsed)
            counters = getattr(self, '_Worker__diagnosticDMLRows', None)
            if counters is not None:
                for target, affected in counters.items():
                    if affected is None:
                        reader._diagnostic('market_db_dml_count_unavailable', stage = target)
                        continue
                    # SQL affected-row actions include inserts and updates, never disk bytes.
                    reader._diagnostic('market_db_dml_rows_affected', affected, stage = stage, type = target)
                    if elapsed > 0:
                        reader._diagnostic('market_db_dml_rows_per_s', affected/elapsed, stage = stage, type = target)
                        reader._diagnostic('market_db_dml_krows_per_s', affected/elapsed/1000, stage = stage, type = target)
        except Exception:
            pass

    def __writeStorageRows(self, pgCursor, target, rows, insertStatus = None):
        if insertStatus is not None:
            insertStatus['fresh'] = True
        # One savepoint protects every page: a late duplicate must also roll back
        # earlier pages before applying the deterministic conflict handling.
        if _STORAGEINSERT_PLAIN_MINROWS <= len(rows):
            pgCursor.execute('SAVEPOINT market_data_insert')
            try:
                execute_values(cur=pgCursor, sql=PGQUERY_FETCHSAVE_DATA[target], argslist=rows,
                               template=PGTEMPLATE_FETCHSAVE_DATA[target], page_size=1000)
            except psycopg2.errors.UniqueViolation:
                reader._diagnostic('market_db_duplicate_batches', stage = target)
                pgCursor.execute('ROLLBACK TO SAVEPOINT market_data_insert')
                pgCursor.execute('RELEASE SAVEPOINT market_data_insert')
            else:
                self.__recordStorageDML(target, len(rows))
                pgCursor.execute('RELEASE SAVEPOINT market_data_insert')
                return rows
        if 1 < len(rows):
            rows = self.__prepareStorageRows(target, rows)
        insert = _STORAGE_INSERT_IGNORE[target]
        for offset in range(0, len(rows), 1000):
            page = rows[offset:offset+1000]
            execute_values(cur=pgCursor, sql=insert, argslist=page,
                           template=PGTEMPLATE_FETCHSAVE_DATA[target], page_size=1000)
            self.__recordStorageDML(target, pgCursor.rowcount)
            if pgCursor.rowcount == len(page):
                continue
            if insertStatus is not None:
                insertStatus['fresh'] = False
            insert, repair, diagnostic, diagnostic_template = self.__storageConflictQueries(target)
            conflicts = self.__storageDiagnosticCount(pgCursor, target, diagnostic, diagnostic_template, page)
            if conflicts:
                reader._diagnostic('market_db_conflicting_rows', conflicts, stage = target)
                self.__logger(message=f"Preserved Existing {target} Values For {conflicts} Conflicting Stored Rows",
                              logType='Warning', color='light_yellow')
            execute_values(cur=pgCursor, sql=repair, argslist=page,
                           template=PGTEMPLATE_FETCHSAVE_DATA[target], page_size=1000)
            self.__recordStorageDML(target, pgCursor.rowcount)
        return rows

    def __decompressStorageChunks(self, pgCursor, data, checkRecent = False):
        from bisect import bisect_left
        # Both configured compression paths target data older than seven days.
        # A failed write checks recent chunks as well on its next retry.
        cutoff = time.time()-7*86400
        timestamps = {f'{target}s'.lower(): [row[0] for row in rows if checkRecent or row[0] < cutoff]
                      for target, rows in data.items() if rows}
        timestamps = {table: times for table, times in timestamps.items() if times}
        if not timestamps:
            return []
        # At most four bounds; resolve the actual relation's schema through regclass.
        bounds = [(table, min(times), max(times)+1) for table, times in timestamps.items()]
        batch_decompress_query = """WITH target_chunks AS (
            SELECT c.chunk_schema, c.chunk_name, c.hypertable_name,
                   EXTRACT(EPOCH FROM c.range_start), EXTRACT(EPOCH FROM c.range_end)
            FROM (VALUES %s) AS bounds(table_name, first_ts, after_ts)
            JOIN pg_class h ON h.oid=to_regclass(bounds.table_name)
            JOIN pg_namespace n ON n.oid=h.relnamespace
            JOIN LATERAL (
                SELECT c.chunk_schema, c.chunk_name, c.hypertable_name, c.range_start, c.range_end
                FROM timescaledb_information.chunks c
                WHERE c.hypertable_schema=n.nspname AND c.hypertable_name=h.relname AND c.is_compressed
                OFFSET 0
            ) c ON c.range_start < to_timestamp(bounds.after_ts)
               AND c.range_end > to_timestamp(bounds.first_ts)
        ) SELECT * FROM target_chunks"""
        execute_values(cur=pgCursor, sql=batch_decompress_query, argslist=bounds, page_size=4)
        candidates = pgCursor.fetchall()
        if not candidates:
            return []
        timestamps = {table: sorted(set(times)) for table, times in timestamps.items()}
        chunks = []
        for schema, name, table, start, end in candidates:
            times = timestamps[table]
            index = bisect_left(times, start)
            if index < len(times) and times[index] < end:
                # Preserve both identifier components, including embedded quotes.
                chunk = '"'+schema.replace('"', '""')+'"."'+name.replace('"', '""')+'"'
                if not chunks:
                    chunks = _StorageChunks()
                chunks.append(chunk)
                chunks.details[chunk] = (table, start, end)
        if chunks:
            pgCursor.execute('SET LOCAL timescaledb.max_tuples_decompressed_per_dml_transaction = 0')
            pgCursor.execute('SELECT decompress_chunk(c_name::regclass, if_compressed => true) FROM unnest(%s::text[]) AS c_name', (chunks,))
            reader._diagnostic('market_db_decompressed_chunks', len(chunks), stage = 'decompress')
            self.__logger(message=f"Decompressed {len(chunks)} HyperTable Chunks Prior To Update", logType='Update', color='light_cyan')
        return chunks

    def __installStorageCompressionGate(self, pgCursor):
        pgCursor.execute("""SELECT n.nspname, pg_get_userbyid(c.relowner), current_user,
                                  en.nspname
                           FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                           CROSS JOIN pg_extension e JOIN pg_namespace en ON en.oid=e.extnamespace
                           WHERE c.oid=to_regclass('descriptors') AND e.extname='timescaledb'""")
        schema, owner, user, extension_schema = pgCursor.fetchone()
        if owner != user:
            raise RuntimeError('Compression gate requires the existing descriptor owner')
        pgCursor.execute("""SELECT pg_get_userbyid(p.proowner) FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
                           WHERE n.nspname=%s AND p.proname=ANY(%s)""",
                         (schema, ['market_chunk_complete', 'market_compress_complete_chunks']))
        if any(row[0] != user for row in pgCursor.fetchall()):
            raise RuntimeError('Compression gate functions have a different existing owner')
        pgCursor.execute(sql.SQL("""CREATE OR REPLACE FUNCTION {schema}.market_chunk_complete(
                p_table text, p_start bigint, p_end bigint) RETURNS boolean
            LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path TO pg_catalog AS $gate$
            DECLARE
                available jsonb;
                dummy jsonb;
                item jsonb;
                first_ts bigint;
                first_observed bigint;
                last_observed bigint;
                covered_until bigint;
                required_start bigint;
                applicable boolean := false;
            BEGIN
                IF p_table NOT IN ('klines','depths','aggtrades','metrics') OR p_start >= p_end THEN
                    RETURN false;
                END IF;
                FOR first_ts,available,dummy IN
                    SELECT CASE p_table WHEN 'klines' THEN d.kline_firstopents WHEN 'depths' THEN d.depth_firstopents
                                        WHEN 'aggtrades' THEN d.aggtrade_firstopents ELSE d.metric_firstopents END,
                           CASE p_table WHEN 'klines' THEN d.klines_availableranges WHEN 'depths' THEN d.depths_availableranges
                                        WHEN 'aggtrades' THEN d.aggtrades_availableranges ELSE d.metrics_availableranges END,
                           CASE p_table WHEN 'klines' THEN d.klines_dummyranges WHEN 'depths' THEN d.depths_dummyranges
                                        WHEN 'aggtrades' THEN d.aggtrades_dummyranges ELSE d.metrics_dummyranges END
                    FROM {schema}.descriptors d LOOP
                    available := COALESCE(NULLIF(available, 'null'::jsonb), '[]'::jsonb);
                    dummy := COALESCE(NULLIF(dummy, 'null'::jsonb), '[]'::jsonb);
                    IF available='[]'::jsonb AND dummy='[]'::jsonb THEN CONTINUE; END IF;
                    SELECT min((r->>0)::bigint), max((r->>1)::bigint)
                    INTO first_observed, last_observed FROM jsonb_array_elements(available||dummy) r;
                    IF last_observed IS NULL OR last_observed < p_start THEN CONTINUE; END IF;
                    IF first_ts IS NULL THEN
                        IF first_observed < p_end THEN RETURN false; END IF;
                        CONTINUE;
                    END IF;
                    IF p_end <= first_ts THEN CONTINUE; END IF;
                    applicable := true;
                    required_start := greatest(p_start, first_ts);
                    FOR item IN SELECT value FROM jsonb_array_elements(dummy) LOOP
                        IF (item->>0)::bigint < p_end AND required_start <= (item->>1)::bigint THEN
                            RETURN false;
                        END IF;
                    END LOOP;
                    covered_until := required_start;
                    FOR item IN SELECT value FROM jsonb_array_elements(available) ORDER BY (value->>0)::bigint LOOP
                        IF (item->>1)::bigint < covered_until THEN CONTINUE; END IF;
                        IF covered_until < (item->>0)::bigint THEN RETURN false; END IF;
                        covered_until := greatest(covered_until, (item->>1)::bigint+1);
                        EXIT WHEN p_end <= covered_until;
                    END LOOP;
                    IF covered_until < p_end THEN RETURN false; END IF;
                END LOOP;
                RETURN applicable;
            END $gate$""").format(schema=sql.Identifier(schema)))
        pgCursor.execute(sql.SQL("""CREATE OR REPLACE PROCEDURE {schema}.market_compress_complete_chunks(
                job_id integer, config jsonb)
            LANGUAGE plpgsql SECURITY INVOKER SET search_path TO pg_catalog AS $job$
            DECLARE
                chunk record;
            BEGIN
                IF config->>'schema' IS DISTINCT FROM {schema_literal} OR
                   config->>'table' NOT IN ('klines','depths','aggtrades','metrics') THEN
                    RAISE EXCEPTION 'Unexpected market compression job scope';
                END IF;
                FOR chunk IN SELECT c.chunk_schema,c.chunk_name,c.hypertable_name,
                                    EXTRACT(EPOCH FROM c.range_start)::bigint AS first_ts,
                                    EXTRACT(EPOCH FROM c.range_end)::bigint AS after_ts
                             FROM timescaledb_information.chunks c
                             WHERE c.hypertable_schema={schema_literal} AND c.hypertable_name=config->>'table'
                               AND NOT c.is_compressed AND c.range_end < now()-INTERVAL '7 days'
                             ORDER BY c.range_start LOOP
                    IF {schema}.market_chunk_complete(chunk.hypertable_name,chunk.first_ts,chunk.after_ts) THEN
                        PERFORM {extension}.compress_chunk(format('%I.%I',chunk.chunk_schema,chunk.chunk_name)::regclass,
                                                           if_not_compressed => true);
                    END IF;
                END LOOP;
            END $job$""").format(schema=sql.Identifier(schema), schema_literal=sql.Literal(schema),
                                  extension=sql.Identifier(extension_schema)))
        # Only the original app's exact seven-day policies are replaced. Retain
        # them paused for rollback; custom/unrelated policies are never changed.
        pgCursor.execute("""SELECT job_id,hypertable_name,schedule_interval,scheduled,next_start
                           FROM timescaledb_information.jobs
                           WHERE hypertable_schema=%s AND hypertable_name=ANY(%s)
                             AND proc_name='policy_compression' AND config->>'compress_after'='7 days'
                             AND schedule_interval=INTERVAL '12 hours'
                             AND NOT config ? 'compress_created_before'
                             AND owner=current_user::regrole""", (schema, ['klines','depths','aggtrades','metrics']))
        policies = pgCursor.fetchall()
        for policy_id, table, interval, scheduled, next_start in policies:
            config = {'schema': schema, 'table': table, 'original_policy_job_id': policy_id}
            pgCursor.execute("""SELECT job_id FROM timescaledb_information.jobs
                               WHERE proc_schema=%s AND proc_name='market_compress_complete_chunks'
                                 AND config=%s::jsonb AND owner=current_user::regrole""", (schema, json.dumps(config)))
            existing = pgCursor.fetchall()
            if len(existing) > 1:
                raise RuntimeError('Duplicate market compression replacement jobs')
            if not existing:
                # A preexisting manually paused policy must remain untouched.
                if not scheduled:
                    continue
                procedure = '"'+schema.replace('"', '""')+'".market_compress_complete_chunks'
                pgCursor.execute(sql.SQL('SELECT {extension}.add_job(%s::regproc,%s,config=>%s::jsonb,initial_start=>%s)').format(
                    extension=sql.Identifier(extension_schema)), (procedure, interval, json.dumps(config), next_start))
                pgCursor.fetchone()
            if scheduled:
                pgCursor.execute(sql.SQL('SELECT {extension}.alter_job(%s,scheduled=>false)').format(
                    extension=sql.Identifier(extension_schema)), (policy_id,))
        self.__compressionGateSchema = schema
        self.__logger(message=f'Market Compression Gate Installed: schema={schema}, matchingDefaultPolicies={len(policies)}',
                      logType='Diagnostic', color='light_cyan')

    def __getCompressibleStorageChunks(self, pgCursor, chunks = None, table = None):
        schema = getattr(self, '_Worker__compressionGateSchema', None)
        if schema is None:
            pgCursor.execute("SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE c.oid=to_regclass('descriptors')")
            schema = pgCursor.fetchone()[0]
        pgCursor.execute(sql.SQL("""SELECT format('%%I.%%I',c.chunk_schema,c.chunk_name)
                           FROM timescaledb_information.chunks c
                           WHERE c.hypertable_schema=%s AND NOT c.is_compressed
                             AND (%s::text IS NULL OR c.hypertable_name=%s)
                             AND ((%s::text[] IS NOT NULL AND to_regclass(format('%%I.%%I',c.chunk_schema,c.chunk_name))=ANY(%s::regclass[]))
                                  OR (%s::text[] IS NULL AND c.range_end < now()-INTERVAL '7 days'))
                             AND {schema}.market_chunk_complete(c.hypertable_name,
                                 EXTRACT(EPOCH FROM c.range_start)::bigint,EXTRACT(EPOCH FROM c.range_end)::bigint)
                           ORDER BY c.range_start""").format(schema=sql.Identifier(schema)),
                         (schema, table, table, chunks, chunks, chunks))
        return [row[0] for row in pgCursor.fetchall()]

    def __recompressStorageChunks(self, pgCursor, chunks, chunkDetails = None):
        if not chunks:
            return
        compressionStarted = time.perf_counter()
        pgCursor.execute('SAVEPOINT market_data_recompression')
        try:
            schema = getattr(self, '_Worker__compressionGateSchema', None)
            if chunkDetails is None:
                chunkDetails = getattr(chunks, 'details', None)
            if chunkDetails is not None and schema is not None:
                # These exact bounds came from this transaction's decompression
                # lookup; only the descriptor contents may have changed since.
                query = sql.SQL('SELECT compress_chunk(c_name::regclass, if_not_compressed => true) '
                                'FROM (VALUES %s) AS c(c_name,table_name,first_ts,after_ts) '
                                'WHERE {}.market_chunk_complete(c.table_name,c.first_ts,c.after_ts)').format(sql.Identifier(schema))
                execute_values(cur=pgCursor, sql=query,
                               argslist=[(chunk, *chunkDetails[chunk]) for chunk in chunks],
                               template='(%s,%s,%s::bigint,%s::bigint)', page_size=len(chunks))
                nCompressed = len(pgCursor.fetchall())
            else:
                chunks = self.__getCompressibleStorageChunks(pgCursor, chunks=chunks)
                if not chunks:
                    return
                pgCursor.execute('SELECT compress_chunk(c_name::regclass, if_not_compressed => true) FROM unnest(%s::text[]) AS c_name', (chunks,))
                nCompressed = len(pgCursor.fetchall())
            reader._diagnostic('market_db_compressed_chunks', nCompressed, stage = 'recompress')
            reader._incident('market_db_failure', recovered = True, stage = 'recompress')
            if nCompressed:
                self.__logger(message=f"Successfully Recompressed {nCompressed} HyperTable Chunks", logType='Update', color='light_cyan')
        except Exception as error:
            reader._storageError(error, 'recompress')
            pgCursor.execute('ROLLBACK TO SAVEPOINT market_data_recompression')
            self.__logger(message=f"HyperTable Recompression Failed; Saved Data Will Remain Available For Periodic Compression. Error: {error}",
                          logType='Warning', color='light_red')
        finally:
            reader._diagnostic('market_db_compression_ms', (time.perf_counter()-compressionStarted)*1000, stage = 'recompress')
            pgCursor.execute('RELEASE SAVEPOINT market_data_recompression')

    def __subtractMetricRanges(self, previous, recovered):
        if not previous:
            return []
        if not recovered:
            return previous
        if not isinstance(previous, (list, tuple)) or not isinstance(recovered, (list, tuple)):
            return subtractRangesFromRanges(previous, recovered)
        # The linear walk requires sorted, disjoint integer intervals. Preserve
        # the original behavior for all other inputs, including malformed ones.
        for ranges in (previous, recovered):
            last_end = None
            for interval in ranges:
                if (not isinstance(interval, (list, tuple)) or len(interval) != 2 or
                        type(interval[0]) is not int or type(interval[1]) is not int or
                        interval[1] < interval[0] or
                        (last_end is not None and interval[0] <= last_end)):
                    return subtractRangesFromRanges(previous, recovered)
                last_end = interval[1]
        remaining = []
        index = 0
        for interval in previous:
            start, end = interval
            while index < len(recovered) and recovered[index][1] < start:
                index += 1
            after = start
            while index < len(recovered) and recovered[index][0] <= end:
                cut_start, cut_end = recovered[index]
                if after < cut_start:
                    remaining.append([after, cut_start-1])
                after = max(after, cut_end+1)
                if end < after:
                    break
                index += 1
            if after <= end:
                remaining.append(interval if after == start else [after, end])
        return remaining

    def __refreshMetricDummyRanges(self, pgCursor, rows, updates, fresh = False):
        if not rows:
            return
        recovered = {}
        for row in rows:
            if row[-1] == FORMATTEDDATATYPE_EMPTY:
                continue
            recovered.setdefault(row[1], []).append([row[2], row[3]])
        incomplete = {}
        # A complete input guarantees complete COALESCE output; only partial rows
        # need to read back the combined stored values after a conflict.
        partial_rows = [row for row in rows if row[-1] == FORMATTEDDATATYPE_INCOMPLETE or
                        (row[-1] != FORMATTEDDATATYPE_EMPTY and any(value is None for value in row[4:7]))]
        if fresh:
            # Successful no-conflict inserts store these exact fields and mtype.
            for row in partial_rows:
                if row[-1] == FORMATTEDDATATYPE_INCOMPLETE or (any(value is None for value in row[4:7]) and
                                                              any(value is not None for value in row[4:7])):
                    incomplete.setdefault(row[1], []).append([row[2], row[3]])
            partial_rows = []
        condition = (f"(m.mtype={FORMATTEDDATATYPE_INCOMPLETE} OR "
                     "((m.open_interest IS NULL OR m.open_interest_value IS NULL OR m.long_short_ratio IS NULL) AND "
                     "(m.open_interest IS NOT NULL OR m.open_interest_value IS NOT NULL OR m.long_short_ratio IS NOT NULL)))")
        query = ("WITH incoming(time,symbol) AS (VALUES %s) "
                 "SELECT m.symbol,m.t_open,m.t_close FROM metrics m JOIN incoming i ON m.time=i.time AND m.symbol=i.symbol "
                 "WHERE "+condition)
        for offset in range(0, len(partial_rows), 1000):
            page = [(r[0], r[1]) for r in partial_rows[offset:offset+1000]]
            pages = self.__storageReadPages(page)
            point_query = self.__storageMetricPointReadQuery(condition, page, pages)
            if point_query is None:
                query_bounded = self.__storageMetricTimeBoundedQuery(query, 'm.time', page, pages)
                execute_values(cur=pgCursor, sql=query_bounded, argslist=page,
                               template='(to_timestamp(%s), %s)', page_size=1000)
            else:
                pgCursor.execute(*point_query)
            for symbol, start, end in pgCursor.fetchall():
                incomplete.setdefault(symbol, []).append([start, end])
        for symbol, ranges in recovered.items():
            previous = updates.get(symbol, self.__marketData[symbol]['metrics_dummyRanges'])
            remaining = self.__subtractMetricRanges(previous, self.__mergeStorageRanges(None, ranges))
            updates[symbol] = self.__mergeStorageRanges(remaining, incomplete.get(symbol))

    def __pp_saveStreamedData(self):
        self.__recordShutdownStorage('stream', 'called')
        #[1]: Timer & DB Condition Check
        t_current_s = time.perf_counter()
        if t_current_s-self.__periodicProcess_lastStreamDataSaved_s < _STREAMDATASAVEINTERVAL_S:
            self.__recordShutdownStorage('stream', 'timerSkip')
            return

        #[2]: Instances
        pgConn   = self.__pgConn_write
        pgCursor = self.__pgCursor_write
        md       = self.__marketData
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[3]: Streamed Data Collection
        sqlParams_data_total    = {'kline': [], 'depth': [], 'aggTrade': [], 'metric': []}
        sqlParams_aRanges_total = {'kline': [], 'depth': [], 'aggTrade': [], 'metric': []}
        sqlParams_dRanges_total = {'kline': [], 'depth': [], 'aggTrade': [], 'metric': []}
        aRanges_new_updated = dict()
        dRanges_new_updated = dict()
        stream_slices = []
        for symbol, md_symbol in md.items():
            for dataType in ('kline', 'depth', 'aggTrade', 'metric'):
                #[3-1]: Stream Range Check
                sData = md_symbol[f'_stream_{dataType}s']
                sData_data   = sData[f'{dataType}s']
                sData_ranges = sData['ranges']
                if not sData_ranges: continue

                #[3-2]: Stream Dummy Range
                sData_ranges_dummy = None
                dIdx_openTS  = COMMONDATAINDEXES['openTime'][dataType]
                dIdx_closeTS = COMMONDATAINDEXES['closeTime'][dataType]
                dIdx_source  = COMMONDATAINDEXES['source'][dataType]
                for dl in sData_data:
                    dl_source = dl[dIdx_source]
                    if dl_source in _FORMATTEDDATATYPE_NOSAVE or (dataType == 'metric' and all(value is None for value in dl[METRICINDEX_OPENINTEREST:METRICINDEX_LONGSHORTRATIO+1])):
                        dl_openTS  = dl[dIdx_openTS]
                        dl_closeTS = dl[dIdx_closeTS]
                        if sData_ranges_dummy is None: sData_ranges_dummy = [[dl_openTS, dl_closeTS],]
                        else:
                            if sData_ranges_dummy[-1][1]+1 == dl_openTS: sData_ranges_dummy[-1][1] = dl_closeTS
                            else:                                        sData_ranges_dummy.append([dl_openTS, dl_closeTS])

                #[3-3]: Overlap Check
                overlapped = set()
                aRanges = md_symbol[f'{dataType}s_availableRanges']
                dRanges = md_symbol[f'{dataType}s_dummyRanges']
                if aRanges is not None and any(checkNewRangeOverlap(ranges = aRanges, range_new = sr) for sr in sData_ranges):
                    overlapped.add('available')
                if dRanges is not None and sData_ranges_dummy is not None and any(checkNewRangeOverlap(ranges = dRanges, range_new = dr) for dr in sData_ranges_dummy): 
                    overlapped.add('dummy')
                if overlapped:
                    self.__logger(message = (f"An Overlap Detected Between The Data Ranges And The Streamed Data. Existing Valid Values Will Be Preserved"
                                             f" * Symbol:                {symbol}\n"
                                             f" * Data Type:             {dataType}\n"
                                             f" * Overlapped             {overlapped}\n"
                                             f" * Available Ranges:      {aRanges}\n"
                                             f" * Dummy Ranges:          {dRanges}\n"
                                             f" * Streamed Ranges:       {sData_ranges}\n"
                                             f" * Streamed Dummy Ranges: {sData_ranges_dummy}"
                                            ), 
                                  logType = 'Warning', 
                                  color   = 'light_red')

                #[3-4]: New Data Ranges
                aRanges_new = self.__mergeStorageRanges(ranges1 = aRanges, ranges2 = sData_ranges)
                dRanges_new = self.__mergeStorageRanges(ranges1 = dRanges, ranges2 = sData_ranges_dummy) if sData_ranges_dummy is not None else None

                #[3-5]: SQL Parameters
                #---[3-5-1]: Kline
                if dataType == 'kline':
                    sqlParams_data = [(kl[KLINDEX_OPENTIME],         # openTS (for to_timestamp(%s))
                                       symbol,                       # symbol
                                       kl[KLINDEX_OPENTIME],         # t_open
                                       kl[KLINDEX_CLOSETIME],        # t_close
                                       kl[KLINDEX_OPENPRICE],        # p_open
                                       kl[KLINDEX_HIGHPRICE],        # p_high
                                       kl[KLINDEX_LOWPRICE],         # p_low
                                       kl[KLINDEX_CLOSEPRICE],       # p_close
                                       kl[KLINDEX_NTRADES],          # nTrades
                                       kl[KLINDEX_VOLBASE],          # base asset volume
                                       kl[KLINDEX_VOLQUOTE],         # quote asset volume
                                       kl[KLINDEX_VOLBASETAKERBUY],  # base asset volume (taker-buy)
                                       kl[KLINDEX_VOLQUOTETAKERBUY], # quote asset volume (taker-buy)
                                       kl[KLINDEX_SOURCE]            # kline type
                                      ) for kl in sData_data if kl[KLINDEX_SOURCE] not in _FORMATTEDDATATYPE_NOSAVE]
                    sqlParams_aRanges = (json.dumps(aRanges_new), symbol)
                    sqlParams_dRanges = (json.dumps(dRanges_new), symbol) if dRanges_new is not None else None

                #---[3-5-2]: Depth
                elif dataType == 'depth':
                    sqlParams_data = [(depth[DEPTHINDEX_OPENTIME],  # openTS (for to_timestamp(%s))
                                       symbol,                      # symbol
                                       depth[DEPTHINDEX_OPENTIME],  # t_open
                                       depth[DEPTHINDEX_CLOSETIME], # t_close
                                       depth[DEPTHINDEX_BIDS5],     # bids5 (-4.0% ~ -5.0%)
                                       depth[DEPTHINDEX_BIDS4],     # bids4 (-3.0% ~ -4.0%)
                                       depth[DEPTHINDEX_BIDS3],     # bids3 (-2.0% ~ -3.0%)
                                       depth[DEPTHINDEX_BIDS2],     # bids2 (-1.0% ~ -2.0%)
                                       depth[DEPTHINDEX_BIDS1],     # bids1 (-0.2% ~ -1.0%)
                                       depth[DEPTHINDEX_BIDS0],     # bids0 ( 0.0% ~ -0.2%)
                                       depth[DEPTHINDEX_ASKS0],     # asks0 ( 0.0% ~  0.2%)
                                       depth[DEPTHINDEX_ASKS1],     # asks1 ( 0.2% ~  1.0%)
                                       depth[DEPTHINDEX_ASKS2],     # asks2 ( 1.0% ~  2.0%)
                                       depth[DEPTHINDEX_ASKS3],     # asks3 ( 2.0% ~  3.0%)
                                       depth[DEPTHINDEX_ASKS4],     # asks4 ( 3.0% ~  4.0%)
                                       depth[DEPTHINDEX_ASKS5],     # asks5 ( 4.0% ~  5.0%)
                                       depth[DEPTHINDEX_SOURCE]     # depth type
                                      ) for depth in sData_data if depth[DEPTHINDEX_SOURCE] not in _FORMATTEDDATATYPE_NOSAVE]
                    sqlParams_aRanges = (json.dumps(aRanges_new), symbol)
                    sqlParams_dRanges = (json.dumps(dRanges_new), symbol) if dRanges_new is not None else None

                #---[3-5-3]: AggTrade
                elif dataType == 'aggTrade':
                    sqlParams_data = [(at[ATINDEX_OPENTIME],     # openTS (for to_timestamp(%s))
                                       symbol,                   # symbol
                                       at[ATINDEX_OPENTIME],     # t_open
                                       at[ATINDEX_CLOSETIME],    # t_close
                                       at[ATINDEX_QUANTITYBUY],  # quantity_buy
                                       at[ATINDEX_QUANTITYSELL], # quantity_sell
                                       at[ATINDEX_NTRADESBUY],   # ntrades_buy
                                       at[ATINDEX_NTRADESSELL],  # ntrades_sell
                                       at[ATINDEX_NOTIONALBUY],  # notional_buy
                                       at[ATINDEX_NOTIONALSELL], # notional_sell
                                       at[ATINDEX_SOURCE]        # aggTrade type
                                      ) for at in sData_data if at[ATINDEX_SOURCE] not in _FORMATTEDDATATYPE_NOSAVE]
                    sqlParams_aRanges = (json.dumps(aRanges_new), symbol)
                    sqlParams_dRanges = (json.dumps(dRanges_new), symbol) if dRanges_new is not None else None

                #---[3-5-4]: Metric
                elif dataType == 'metric':
                    sqlParams_data = [(at[METRICINDEX_OPENTIME],          # openTS (for to_timestamp(%s))
                                       symbol,                            # symbol
                                       at[METRICINDEX_OPENTIME],          # t_open
                                       at[METRICINDEX_CLOSETIME],         # t_close
                                       at[METRICINDEX_OPENINTEREST],      # open_interest
                                       at[METRICINDEX_OPENINTERESTVALUE], # open_interest_value
                                       at[METRICINDEX_LONGSHORTRATIO],    # long_short_ratio
                                       at[METRICINDEX_SOURCE]             # aggTrade type
                                      ) for at in sData_data if self.__isSavableMarketRow('metric', at)]
                    sqlParams_aRanges = (json.dumps(aRanges_new), symbol)
                    sqlParams_dRanges = (json.dumps(dRanges_new), symbol) if dRanges_new is not None else None

                #[3-6]: Collection
                #---[3-6-1]: Data
                sqlParams_data_total[dataType].extend(sqlParams_data)
                #---[3-6-2]: Available Ranges
                sqlParams_aRanges_total[dataType].append(sqlParams_aRanges)
                if symbol not in aRanges_new_updated: aRanges_new_updated[symbol] = dict()
                aRanges_new_updated[symbol][dataType] = aRanges_new
                #---[3-6-3]: Dummy Ranges
                if dRanges_new is not None: 
                    sqlParams_dRanges_total[dataType].append(sqlParams_dRanges)
                    if symbol not in dRanges_new_updated: dRanges_new_updated[symbol] = dict()
                    dRanges_new_updated[symbol][dataType] = dRanges_new

                #[3-7]: Retain Buffer Until Commit
                stream_slices.append((sData_data, len(sData_data), sData_ranges, len(sData_ranges)))

        #[4]: DB Update
        #---[4-2]: Queries Execution
        dbUpdated = False
        if not stream_slices:
            self.__recordShutdownStorage('stream', 'emptySelection')
        if stream_slices and self.__checkDBBusy():
            self.__recordShutdownStorage('stream', 'busyCheckError' if getattr(self, '_Worker__dbBusyCheckError', False) else 'busySkip')
            return
        self.__periodicProcess_lastStreamDataSaved_s = t_current_s
        if stream_slices:
            storageStarted = time.perf_counter()
            self.__beginStorageDiagnostics()
            self.__recordShutdownStorage('stream', 'sqlAttempt')
            #[4-2-1]: Expeceted Behavior
            try:
                decompressed_chunks = self.__decompressStorageChunks(pgCursor, sqlParams_data_total, getattr(self, '_Worker__streamStorageRetry', False))
                #[4-2-1-1]: Klines
                if sqlParams_data_total['kline']:
                    sqlParams_data_total['kline'] = self.__writeStorageRows(pgCursor, 'kline', sqlParams_data_total['kline'])
                if sqlParams_aRanges_total['kline']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_ARANGES['kline'], sqlParams_aRanges_total['kline'])
                if sqlParams_dRanges_total['kline']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_DRANGES['kline'], sqlParams_dRanges_total['kline'])
                #[4-2-1-2]: Depths
                if sqlParams_data_total['depth']:
                    sqlParams_data_total['depth'] = self.__writeStorageRows(pgCursor, 'depth', sqlParams_data_total['depth'])
                if sqlParams_aRanges_total['depth']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_ARANGES['depth'], sqlParams_aRanges_total['depth'])
                if sqlParams_dRanges_total['depth']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_DRANGES['depth'], sqlParams_dRanges_total['depth'])
                #[4-2-1-3]: AggTrades
                if sqlParams_data_total['aggTrade']:
                    sqlParams_data_total['aggTrade'] = self.__writeStorageRows(pgCursor, 'aggTrade', sqlParams_data_total['aggTrade'])
                if sqlParams_aRanges_total['aggTrade']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_ARANGES['aggTrade'], sqlParams_aRanges_total['aggTrade'])
                if sqlParams_dRanges_total['aggTrade']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_DRANGES['aggTrade'], sqlParams_dRanges_total['aggTrade'])
                #[4-2-1-4]: Metrics
                metric_insert_status = {}
                if sqlParams_data_total['metric']:
                    sqlParams_data_total['metric'] = self.__writeStorageRows(pgCursor, 'metric', sqlParams_data_total['metric'], metric_insert_status)
                if sqlParams_aRanges_total['metric']:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_ARANGES['metric'], sqlParams_aRanges_total['metric'])
                metric_dummy_updates = {symbol: updates['metric'] for symbol, updates in dRanges_new_updated.items() if 'metric' in updates}
                self.__refreshMetricDummyRanges(pgCursor, sqlParams_data_total['metric'], metric_dummy_updates, metric_insert_status.get('fresh', False))
                for symbol, ranges in metric_dummy_updates.items():
                    dRanges_new_updated.setdefault(symbol, {})['metric'] = ranges
                if metric_dummy_updates:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_DRANGES['metric'], [(json.dumps(ranges), symbol) for symbol, ranges in metric_dummy_updates.items()])
                #[4-2-1-4]: Commit
                self.__recompressStorageChunks(pgCursor, decompressed_chunks)
                pgConn.commit()
                dbUpdated = True
                self.__recordShutdownStorage('stream', 'committed')
                self.__reportStorageCommit('stream', sqlParams_data_total, storageStarted)
                reader._diagnostic('market_db_save_ms', (time.perf_counter()-storageStarted)*1000, stage = 'stream')
                self.__streamStorageRetry = False
            #[4-2-2]: Index Corruption Handling (Auto REINDEX)
            except psycopg2.errors.IndexCorrupted as e:
                self.__recordShutdownStorage('stream', 'sqlException', e)
                self.__streamStorageRetry = True
                pgConn.rollback()
                try:
                    self.__logger(message = (f"Index Corruption Detected While Attempting To Update DB With The The Streamed Data. Attempting Auto REINDEX.\n"
                                             f" * Error: {e}"),
                                  logType = 'Warning',
                                  color   = 'light_yellow')
                    match = re.search(r'index "([^"]+)"', str(e))
                    if match:
                        index_name = match.group(1)
                        pgConn.autocommit = True
                        pgCursor.execute(f'REINDEX INDEX "{index_name}";')
                        pgConn.autocommit = False
                        self.__logger(message = f"Successfully Reindexed '{index_name}'. Will Retry On Next Cycle.",
                                      logType = 'Update',
                                      color   = 'light_green')
                    else:
                        self.__logger(message = f"Could Not Extract Index Name From Error. Manual REINDEX Required.",
                                      logType = 'Error',
                                      color   = 'light_red')
                except Exception as reindex_e:
                    pgConn.autocommit = False
                    self.__logger(message = (f"Auto REINDEX Failed. Manual Intervention Required.\n"
                                             f" * Error:          {reindex_e}\n"
                                             f" * Detailed Trace: {traceback.format_exc()}"),
                                  logType = 'Error',
                                  color   = 'light_red')
            #[4-2-3]: General Exception Handling
            except Exception as e:
                self.__recordShutdownStorage('stream', 'sqlException', e)
                self.__streamStorageRetry = True
                self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Update DB With The Streamed Data. User Attention Advised.\n"
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                              logType = 'Warning', 
                              color   = 'light_red')
                pgConn.rollback()

        #[5]: Announcement
        if dbUpdated:
            for data, data_count, ranges, range_count in stream_slices:
                del data[:data_count]
                del ranges[:range_count]
            self.__recordShutdownStorage('stream', 'buffersUpdated')
            for symbol, updates in aRanges_new_updated.items():
                for target, ranges in updates.items():
                    md[symbol][f'{target}s_availableRanges'] = ranges
            for symbol, updates in dRanges_new_updated.items():
                for target, ranges in updates.items():
                    md[symbol][f'{target}s_dummyRanges'] = ranges
                    if ranges and md[symbol]['collecting'][1]:
                        self.__scheduleMarketRecovery(symbol, target)
            for symbol, updates in dRanges_new_updated.items():
                if 'metric' in updates:
                    self.__confirmRecentMetricRecovery(symbol)
            #[5-1]: IPC
            #---[5-1-1]: Dummy Ranges
            for symbol, updates in dRanges_new_updated.items():
                md_symbol = md[symbol]
                #[5-1-1-1]: Local Tracker & PRD
                for dataType, dRanges_new in updates.items():
                    md_symbol[f'{dataType}s_dummyRanges'] = dRanges_new
                    prdEdit_prdAddress = ('CURRENCIES', symbol, f'{dataType}s_dummyRanges')
                    for procName in md_symbol['_subscribers']:
                        func_sendPRDEDIT(targetProcess = procName, 
                                         prdAddress    = prdEdit_prdAddress, 
                                         prdContent    = dRanges_new)
                #[5-1-1-2]: FAR
                far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': (f'{dataType}s_dummyRanges',)} for dataType in updates]}
                for procName in md_symbol['_subscribers']:
                    func_sendFAR(targetProcess  = procName, 
                                 functionID     = 'onCurrenciesUpdate',
                                 functionParams = far_functionParams, 
                                 farrHandler    = None)
            #---[5-1-2]: Available Ranges
            for symbol, updates in aRanges_new_updated.items():
                md_symbol = md[symbol]
                #[5-1-2-1]: Local Tracker & PRD
                for dataType, aRanges_new in updates.items():
                    md_symbol[f'{dataType}s_availableRanges'] = aRanges_new
                    prdEdit_prdAddress = ('CURRENCIES', symbol, f'{dataType}s_availableRanges')
                    for procName in md_symbol['_subscribers']:
                        func_sendPRDEDIT(targetProcess = procName, 
                                         prdAddress    = prdEdit_prdAddress, 
                                         prdContent    = aRanges_new)
                #[5-1-2-2]: FAR
                far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': (f'{dataType}s_availableRanges',)} for dataType in updates]}
                for procName in md_symbol['_subscribers']:
                    func_sendFAR(targetProcess  = procName, 
                                 functionID     = 'onCurrenciesUpdate',
                                 functionParams = far_functionParams, 
                                 farrHandler    = None)
                    
            #[5-2]: Logger
            nSymbols = len(aRanges_new_updated)
            nData    = sum(len(dataList) for dataList in sqlParams_data_total.values())
            self.__logger(message = f"Successfully Saved {nData} Streamed Data For {nSymbols} Symbols", 
                          logType = 'Update', 
                          color   = 'light_green')
    
    def __pp_saveFetchedData(self):
        self.__recordShutdownStorage('fetch', 'called')
        #[2]: Instances
        md               = self.__marketData
        fReqs            = self.__fetchRequests
        pgConn           = self.__pgConn_write
        pgCursor         = self.__pgCursor_write
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[3]: Data Collection
        data_collected     = {'kline': [],     'depth': [],     'aggTrade': [],     'metric': []}
        data_slice_counts  = {'kline': dict(), 'depth': dict(), 'aggTrade': dict(), 'metric': dict()}
        aRanges_bf_updates = {'kline': dict(), 'depth': dict(), 'aggTrade': dict(), 'metric': dict()}
        dRanges_bf_updates = {'kline': dict(), 'depth': dict(), 'aggTrade': dict(), 'metric': dict()}
        aRanges_db_updates = {'kline': dict(), 'depth': dict(), 'aggTrade': dict(), 'metric': dict()}
        dRanges_db_updates = {'kline': dict(), 'depth': dict(), 'aggTrade': dict(), 'metric': dict()}
        nRemaining = _FETCHSAVECHUNKSIZE
        for symbol, md_symbol in md.items():
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dIdx_openTime  = COMMONDATAINDEXES['openTime'][target]
                dIdx_closeTime = COMMONDATAINDEXES['closeTime'][target]
                dIdx_source    = COMMONDATAINDEXES['source'][target]
                for fType in ('fill', 'refetch', 'import'):
                    #[3-1]: Instances
                    fBuffer = md_symbol[f'_fetch_{target}s_{fType}']
                    fBuffer_data = fBuffer['data']
                    if not fBuffer['data']: continue
                    
                    #[3-2]: Data Selection
                    nSliced     = 0
                    nBufferData = len(fBuffer_data)
                    data_selected_valid = []
                    while nSliced < nBufferData and 0 < nRemaining:
                        row = fBuffer_data[nSliced]
                        nSliced += 1
                        if row[dIdx_source] not in _FORMATTEDDATATYPE_NOSAVE or (target == 'metric' and self.__isSavableMarketRow(target, row)):
                            nRemaining -= 1
                            data_selected_valid.append(row)
                    data_selected = fBuffer['data'][:nSliced]
                    data_slice_counts[target][(symbol, fType)] = nSliced

                    #[3-3]: Selected Data Range
                    aRanges_selected = []
                    dRanges_selected = []
                    for dl in data_selected:
                        dl_tOpen  = dl[dIdx_openTime]
                        dl_tClose = dl[dIdx_closeTime]
                        dl_source = dl[dIdx_source]
                        if aRanges_selected and aRanges_selected[-1][1]+1 == dl_tOpen:
                            aRanges_selected[-1][1] = dl_tClose
                        else:
                            aRanges_selected.append([dl_tOpen, dl_tClose])
                        if dl_source in _FORMATTEDDATATYPE_NOSAVE or (target == 'metric' and all(value is None for value in dl[METRICINDEX_OPENINTEREST:METRICINDEX_LONGSHORTRATIO+1])):
                            if dRanges_selected and dRanges_selected[-1][1]+1 == dl_tOpen:
                                dRanges_selected[-1][1] = dl_tClose
                            else:
                                dRanges_selected.append([dl_tOpen, dl_tClose])
                    
                    aRanges_selected = self.__mergeStorageRanges(None, aRanges_selected)
                    dRanges_selected = self.__mergeStorageRanges(None, dRanges_selected)

                    #[3-4]: Range Updates Record
                    #---[3-4-1]: Buffer
                    aRanges_bf_updates[target][(symbol, fType)] = subtractRangesFromRanges(ranges1=fBuffer['availableRanges'], ranges2=aRanges_selected)
                    if fType == 'fill':
                        dRanges_bf_updates[target][(symbol, fType)] = subtractRangesFromRanges(ranges1=fBuffer['dummyRanges'], ranges2=dRanges_selected)
                    #---[3-4-2] DB
                    aRanges_db_prev = aRanges_db_updates[target].get(symbol, md_symbol[f'{target}s_availableRanges'])
                    dRanges_db_prev = dRanges_db_updates[target].get(symbol, md_symbol[f'{target}s_dummyRanges'])
                    if fType == 'fill':
                        aRanges_db_updates[target][symbol] = self.__mergeStorageRanges(ranges1=aRanges_db_prev, ranges2=aRanges_selected)
                        dRanges_db_updates[target][symbol] = self.__mergeStorageRanges(ranges1=dRanges_db_prev, ranges2=dRanges_selected)
                    elif fType in ('refetch', 'import'):
                        aRanges_db_updates[target][symbol] = self.__mergeStorageRanges(aRanges_db_prev, aRanges_selected)
                        recovered_ranges = subtractRangesFromRanges(ranges1=aRanges_selected, ranges2=dRanges_selected)
                        dRanges_db_updates[target][symbol] = self.__mergeStorageRanges(
                            subtractRangesFromRanges(ranges1=dRanges_db_prev, ranges2=recovered_ranges), dRanges_selected)

                    #[3-5]: Selected Data Formatting
                    if target == 'kline':
                        data_formatted = [(kl[KLINDEX_OPENTIME],         # openTS (for to_timestamp(%s))
                                           symbol,                       # symbol
                                           kl[KLINDEX_OPENTIME],         # t_open
                                           kl[KLINDEX_CLOSETIME],        # t_close
                                           kl[KLINDEX_OPENPRICE],        # p_open
                                           kl[KLINDEX_HIGHPRICE],        # p_high
                                           kl[KLINDEX_LOWPRICE],         # p_low
                                           kl[KLINDEX_CLOSEPRICE],       # p_close
                                           kl[KLINDEX_NTRADES],          # nTrades
                                           kl[KLINDEX_VOLBASE],          # base asset volume
                                           kl[KLINDEX_VOLQUOTE],         # quote asset volume
                                           kl[KLINDEX_VOLBASETAKERBUY],  # base asset volume (taker-buy)
                                           kl[KLINDEX_VOLQUOTETAKERBUY], # quote asset volume (taker-buy)
                                           kl[KLINDEX_SOURCE]            # kline type
                                          ) for kl in data_selected_valid]
                    elif target == 'depth':
                        data_formatted = [(depth[DEPTHINDEX_OPENTIME],  # openTS (for to_timestamp(%s))
                                           symbol,                      # symbol
                                           depth[DEPTHINDEX_OPENTIME],  # t_open
                                           depth[DEPTHINDEX_CLOSETIME], # t_close
                                           depth[DEPTHINDEX_BIDS5],     # bids5 (-4.0% ~ -5.0%)
                                           depth[DEPTHINDEX_BIDS4],     # bids4 (-3.0% ~ -4.0%)
                                           depth[DEPTHINDEX_BIDS3],     # bids3 (-2.0% ~ -3.0%)
                                           depth[DEPTHINDEX_BIDS2],     # bids2 (-1.0% ~ -2.0%)
                                           depth[DEPTHINDEX_BIDS1],     # bids1 (-0.2% ~ -1.0%)
                                           depth[DEPTHINDEX_BIDS0],     # bids0 ( 0.0% ~ -0.2%)
                                           depth[DEPTHINDEX_ASKS0],     # asks0 ( 0.0% ~  0.2%)
                                           depth[DEPTHINDEX_ASKS1],     # asks1 ( 0.2% ~  1.0%)
                                           depth[DEPTHINDEX_ASKS2],     # asks2 ( 1.0% ~  2.0%)
                                           depth[DEPTHINDEX_ASKS3],     # asks3 ( 2.0% ~  3.0%)
                                           depth[DEPTHINDEX_ASKS4],     # asks4 ( 3.0% ~  4.0%)
                                           depth[DEPTHINDEX_ASKS5],     # asks5 ( 4.0% ~  5.0%)
                                           depth[DEPTHINDEX_SOURCE]     # depth type
                                          ) for depth in data_selected_valid]
                    elif target == 'aggTrade':
                        data_formatted = [(at[ATINDEX_OPENTIME],     # openTS (for to_timestamp(%s))
                                           symbol,                   # symbol
                                           at[ATINDEX_OPENTIME],     # t_open
                                           at[ATINDEX_CLOSETIME],    # t_close
                                           at[ATINDEX_QUANTITYBUY],  # quantity_buy
                                           at[ATINDEX_QUANTITYSELL], # quantity_sell
                                           at[ATINDEX_NTRADESBUY],   # ntrades_buy
                                           at[ATINDEX_NTRADESSELL],  # ntrades_sell
                                           at[ATINDEX_NOTIONALBUY],  # notional_buy
                                           at[ATINDEX_NOTIONALSELL], # notional_sell
                                           at[ATINDEX_SOURCE]        # aggTrade type
                                          ) for at in data_selected_valid]
                    elif target == 'metric':
                        data_formatted = [(metric[METRICINDEX_OPENTIME],          # openTS (for to_timestamp(%s))
                                           symbol,                                # symbol
                                           metric[METRICINDEX_OPENTIME],          # t_open
                                           metric[METRICINDEX_CLOSETIME],         # t_close
                                           metric[METRICINDEX_OPENINTEREST],      # open_interest
                                           metric[METRICINDEX_OPENINTERESTVALUE], # open_interest_value
                                           metric[METRICINDEX_LONGSHORTRATIO],    # long_short_ratio
                                           metric[METRICINDEX_SOURCE]             # metric type
                                          ) for metric in data_selected_valid]
                    data_collected[target].extend(data_formatted)
                    if nRemaining <= 0: break
                if nRemaining <= 0: break
            if nRemaining <= 0: break
        if not any(data_slice_counts[target] for target in ('kline', 'depth', 'aggTrade', 'metric')):
            self.__recordShutdownStorage('fetch', 'emptySelection')
            return
        if self.__checkDBBusy():
            self.__recordShutdownStorage('fetch', 'busyCheckError' if getattr(self, '_Worker__dbBusyCheckError', False) else 'busySkip')
            return
        
        #[4]: SQL Parameters
        pgParams_data = {'kline':    data_collected['kline'],
                         'depth':    data_collected['depth'],
                         'aggTrade': data_collected['aggTrade'],
                         'metric':   data_collected['metric']}
        pgParams_aRanges = {'kline':    [(json.dumps(aRanges_new), symbol) for symbol, aRanges_new in aRanges_db_updates['kline'].items()],
                            'depth':    [(json.dumps(aRanges_new), symbol) for symbol, aRanges_new in aRanges_db_updates['depth'].items()],
                            'aggTrade': [(json.dumps(aRanges_new), symbol) for symbol, aRanges_new in aRanges_db_updates['aggTrade'].items()],
                            'metric':   [(json.dumps(aRanges_new), symbol) for symbol, aRanges_new in aRanges_db_updates['metric'].items()]}
        pgParams_dRanges = {'kline':    [(json.dumps(dRanges_new), symbol) for symbol, dRanges_new in dRanges_db_updates['kline'].items()],
                            'depth':    [(json.dumps(dRanges_new), symbol) for symbol, dRanges_new in dRanges_db_updates['depth'].items()],
                            'aggTrade': [(json.dumps(dRanges_new), symbol) for symbol, dRanges_new in dRanges_db_updates['aggTrade'].items()],
                            'metric':   [(json.dumps(dRanges_new), symbol) for symbol, dRanges_new in dRanges_db_updates['metric'].items()]}

        #[5]: DB Update
        dbUpdated = False
        #---[5-1]: Expected Behavior
        try:
            #[5-1-1]: Decompression (If Needed)
            storageStarted = time.perf_counter()
            self.__beginStorageDiagnostics()
            self.__recordShutdownStorage('fetch', 'sqlAttempt')
            decompressed_chunks = self.__decompressStorageChunks(pgCursor, pgParams_data, getattr(self, '_Worker__fetchedStorageRetry', False))

            #[5-1-2]: Data Insertion & Update
            metric_insert_status = {}
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                if pgParams_data[target]:
                    pgParams_data[target] = self.__writeStorageRows(pgCursor, target, pgParams_data[target], metric_insert_status if target == 'metric' else None)
                if target == 'metric':
                    self.__refreshMetricDummyRanges(pgCursor, pgParams_data[target], dRanges_db_updates[target], metric_insert_status.get('fresh', False))
                    pgParams_dRanges[target] = [(json.dumps(ranges), symbol) for symbol, ranges in dRanges_db_updates[target].items()]
                if pgParams_aRanges[target]:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_ARANGES[target], pgParams_aRanges[target])
                if pgParams_dRanges[target]:
                    pgCursor.executemany(PGQUERY_FETCHSAVE_DRANGES[target], pgParams_dRanges[target])

            #[5-1-3]: Recompression
            self.__recompressStorageChunks(pgCursor, decompressed_chunks)

            #[5-1-4]: Commit
            pgConn.commit()
            dbUpdated = True
            self.__recordShutdownStorage('fetch', 'committed')
            self.__reportStorageCommit('fetch', pgParams_data, storageStarted)
            reader._diagnostic('market_db_save_ms', (time.perf_counter()-storageStarted)*1000, stage = 'fetch')
            self.__fetchedStorageRetry = False
        #---[5-2]: Index Corruption Handling (Auto REINDEX)
        except psycopg2.errors.IndexCorrupted as e:
            self.__recordShutdownStorage('fetch', 'sqlException', e)
            self.__fetchedStorageRetry = True
            pgConn.rollback()
            try:
                self.__logger(message = (f"Index Corruption Detected While Attempting To Update DB With The Fetched Data. Attempting Auto REINDEX.\n"
                                         f" * Error: {e}"),
                              logType = 'Warning',
                              color   = 'light_yellow')
                match = re.search(r'index "([^"]+)"', str(e))
                if match:
                    index_name = match.group(1)
                    pgConn.autocommit = True
                    pgCursor.execute(f'REINDEX INDEX "{index_name}";')
                    pgConn.autocommit = False
                    self.__logger(message = f"Successfully Reindexed '{index_name}'. Will Retry On Next Cycle.",
                                  logType = 'Update',
                                  color   = 'light_green')
                else:
                    self.__logger(message = f"Could Not Extract Index Name From Error. Manual REINDEX Required.",
                                  logType = 'Error',
                                  color   = 'light_red')
            except Exception as reindex_e:
                pgConn.autocommit = False
                self.__logger(message = (f"Auto REINDEX Failed. Manual Intervention Required.\n"
                                         f" * Error:          {reindex_e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"),
                              logType = 'Error',
                              color   = 'light_red')
        #---[5-3]: General Exception Handling
        except Exception as e:
            self.__recordShutdownStorage('fetch', 'sqlException', e)
            self.__fetchedStorageRetry = True
            pgConn.rollback()
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Update DB With The Fetched Data. User Attention Advised.\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"
                                    ), 
                          logType = 'Warning', 
                          color   = 'light_red')
            pgConn.rollback()
        if not dbUpdated: return

        for symbol in dRanges_db_updates['metric']:
            recovery = self.__fetchRequests.get('recovery', {}).get((symbol, 'metric'))
            if recovery is not None and time.time()-recovery.get('lastCommitLog', 0) >= 60:
                recovery['lastCommitLog'] = time.time()
                self.__logMetricRecovery(symbol, 'db_committed', recovery, dRanges_db_updates['metric'][symbol] or [],
                    summary={'rows': sum(row[1] == symbol for row in data_collected['metric'])})

        #---[6-2]: Buffer Update
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            for (symbol, fType), slice_len in data_slice_counts[target].items():
                fBuffer = md[symbol][f'_fetch_{target}s_{fType}']
                #[6-2-1]: Buffer Data
                fBuffer['data'] = fBuffer['data'][slice_len:]
                #[6-2-2]: Buffer Range
                if fBuffer['data']:
                    fBuffer['availableRanges'] = aRanges_bf_updates[target].get((symbol, fType))
                    if fType == 'fill':
                        fBuffer['dummyRanges'] = dRanges_bf_updates[target].get((symbol, fType))
                else:
                    fBuffer['availableRanges'] = None
                    if fType == 'fill':
                        fBuffer['dummyRanges'] = None

        #[6-2]: Buffer Length Counter Update
        saved_rows = sum(sum(counts.values()) for counts in data_slice_counts.values())
        self.__recordShutdownStorage('fetch', 'buffersUpdated')
        with self.__fetchFlowLock:
            fReqs['validBufferLength'] -= (_FETCHSAVECHUNKSIZE - nRemaining)
            fReqs['bufferedRows'] = max(0, fReqs.get('bufferedRows', saved_rows)-saved_rows)
        for rType, rUpdates in [('available', aRanges_db_updates), ('dummy', dRanges_db_updates)]:
            for target, symbol_dict in rUpdates.items():
                for symbol, ranges_new in symbol_dict.items():
                    md[symbol][f'{target}s_{rType}Ranges'] = ranges_new
                    if rType == 'dummy' and ranges_new and md[symbol]['collecting'][1]:
                        self.__scheduleMarketRecovery(symbol, target)
        self.__updateFetchFlowControl()

        #[6]: Ranges Update & Announcement
        for symbol in dRanges_db_updates['metric']:
            self.__confirmRecentMetricRecovery(symbol)
        #---[6-1]: Local DB Range Update & Announcement
        for rType, rUpdates in [('available', aRanges_db_updates), ('dummy', dRanges_db_updates)]:
            for target, symbol_dict in rUpdates.items():
                for symbol, ranges_new in symbol_dict.items():
                    md_symbol = md[symbol]
                    #[6-1-1]: Range
                    md_symbol[f'{target}s_{rType}Ranges'] = ranges_new
                    #[6-1-2]: Announcement
                    prdEdit_prdAddress = ('CURRENCIES', symbol, f'{target}s_{rType}Ranges')
                    far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': (f'{target}s_{rType}Ranges',)}]}
                    for procName in md_symbol['_subscribers']:
                        func_sendPRDEDIT(targetProcess = procName, 
                                         prdAddress    = prdEdit_prdAddress, 
                                         prdContent    = ranges_new)
                        func_sendFAR(targetProcess  = procName, 
                                     functionID     = 'onCurrenciesUpdate',
                                     functionParams = far_functionParams, 
                                     farrHandler    = None)

        #[7]: Fetch Status Update
        t_current_ns = time.perf_counter_ns()
        if fReqs['lastProcessTime_ns'] is not None:
            tElapsed_ns = time.perf_counter_ns()-fReqs['lastProcessTime_ns']
            fSpeeds     = dict()
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dLen   = len(data_collected[target])
                fSpeed = dLen*60/tElapsed_ns*1e9 if 0 < dLen else None
                if fSpeed is not None:
                    # These are processed input rows, not net valid-history seconds or disk bytes.
                    reader._diagnostic('market_fetch_processed_rows_per_s', fSpeed/60, stage = target)
                    reader._diagnostic('market_fetch_processed_krows_per_s', fSpeed/60000, stage = target)
                fSpeeds[target] = fSpeed
            self.__updateFetchStatus(fetchSpeeds = fSpeeds)
        fReqs['lastProcessTime_ns'] = t_current_ns

        #[9]: Logging
        nSaved_kline_fill    = len(data_collected['kline'])
        nSaved_depth_fill    = len(data_collected['depth'])
        nSaved_aggTrade_fill = len(data_collected['aggTrade'])
        nSaved_metric_fill   = len(data_collected['metric'])
        nSaved_total = (nSaved_kline_fill+nSaved_depth_fill+nSaved_aggTrade_fill+nSaved_metric_fill)
        self.__logger(message = (f"Succesfully Saved Fetched Market Data.\n"
                                 f" * KLINE:    {nSaved_kline_fill}\n"
                                 f" * DEPTH:    {nSaved_depth_fill}\n"
                                 f" * AGGTRADE: {nSaved_aggTrade_fill}\n"
                                 f" * METRIC:   {nSaved_metric_fill}\n"
                                 f" * Total:    {nSaved_total}"
                                 ), 
                      logType = 'Update', 
                      color   = 'light_green')

    @staticmethod
    def __mergeRecoveryRanges(*collections):
        ranges = sorted([list(item) for collection in collections if collection for item in collection])
        merged = []
        for begin, end in ranges:
            if merged and begin <= merged[-1][1]+1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([begin, end])
        return merged

    @staticmethod
    def __summarizeMetricRecoveryRows(rows):
        summary = {'rows': 0, 'complete': 0, 'allMissing': 0,
                   'openInterestMissing': 0, 'openInterestValueMissing': 0, 'longShortRatioMissing': 0}
        for row in rows:
            missing = tuple(value is None for value in row[2:5])
            summary['rows'] += 1
            summary['complete'] += not any(missing)
            summary['allMissing'] += all(missing)
            for name, absent in zip(('openInterestMissing', 'openInterestValueMissing', 'longShortRatioMissing'), missing):
                summary[name] += absent
        return summary

    def __logMetricRecovery(self, symbol, event, recovery, ranges, requestID = None, summary = None):
        # Fixed-size summaries and a bounded range sample; no row payloads or DB reads.
        retry = ''
        if 'dispatch' in event or 'failed' in event:
            request = self.__fetchRequests['active']['metric'].get(requestID)
            mode = request.get('recoveryMode', recovery.get('mode')) if request is not None else recovery.get('mode')
            lanes = recovery.get('lanes')
            lane = lanes.get(mode) if lanes is not None else None
            groupID = request.get('recentGroup') if request is not None else recovery.get('recentGroup')
            if lane is not None and mode == 'recent' and groupID is not None:
                lane = request.get('recentRetry', lane) if request is not None else recovery.get('recentRetry', lane)
            retry = f', mode={mode}, modeAttempts={lane["attempts"] if lane is not None else 0}, nextRetry={lane["deadline"] if lane is not None else None}'
            if groupID is not None:
                retry += f', recentGroup={groupID}'
        self.__logger(message = (f'Metric Recovery: event={event}, symbol={symbol}, '
                                 f'serial={recovery.get("serial")}, requestID={requestID}, '
                                 f'attempts={recovery.get("attempts", 0)}, rangeCount={len(ranges)}, '
                                 f'rangeSample={ranges[:3]}, observedFields={summary}{retry}'),
                      logType = 'Diagnostic', color = 'light_cyan')

    @staticmethod
    def __metricRecoveryDelay(mode, attempts):
        # Retry state is initialized at zero and saturated at six on every attempt.
        return ((60, 60, 120, 240, 480, 600, 600) if mode == 'recent' else
                (120, 120, 240, 480, 960, 1800, 1800))[attempts]

    def __syncMetricRecoveryLanes(self, recovery, ranges, now, immediate = False):
        # Metrics use the fixed five-minute interval; identical to the common tick helper with nTicks=0.
        cutoff = int((int(now)-28*86400)/constants.KLINTERVAL_METRICS_S)*constants.KLINTERVAL_METRICS_S
        if recovery.get('laneCutoff') == cutoff and recovery.get('laneRanges') == ranges:
            historical = recovery['lanes'].get('historical')
            if immediate and historical is not None and historical['attempts'] == 0:
                historical['deadline'] = min(historical['deadline'], now)
            return cutoff
        recovery['laneCutoff'] = cutoff
        recovery['laneRanges'] = ranges
        lanes = recovery.get('lanes')
        initial = lanes is None
        if lanes is None:
            lanes = {}
            recovery['lanes'] = lanes
        recentRanges = self.__metricRecoveryRanges(ranges, 'recent', cutoff) if ranges else []
        historicalPresent = bool(ranges) and ranges[0][0] < cutoff
        lane = lanes.get('recent')
        if not recentRanges:
            lanes.pop('recent', None)
            recovery.pop('initialImmediate', None)
        else:
            if lane is None:
                groupID = recovery.get('recentGroupSerial', 0)+1
                recovery['recentGroupSerial'] = groupID
                deadline = now+(0 if initial and immediate else 60)
                lane = {'groups': [{'id': groupID, 'ranges': recentRanges, 'attempts': 0, 'deadline': deadline}],
                        'attempts': 0, 'deadline': deadline}
                lanes['recent'] = lane
                if initial and immediate:
                    recovery['initialImmediate'] = True
            else:
                groups = lane['groups']
                known = groups[0]['ranges'] if len(groups) == 1 else self.__mergeRecoveryRanges(*(group['ranges'] for group in groups))
                removed = subtractRangesFromRanges(known, recentRanges)
                if removed:
                    for group in groups:
                        group['ranges'] = subtractRangesFromRanges(group['ranges'], removed)
                    if not groups[0]['ranges']:
                        recovery.pop('initialImmediate', None)
                    groups[:] = [group for group in groups if group['ranges']]
                added = subtractRangesFromRanges(recentRanges, known)
                if added:
                    # Startup discoveries join the still-unattempted immediate batch.
                    # After dispatch, new observations receive their own first wait.
                    deadline = now+60
                    pending = (groups[0] if groups and immediate and recovery.get('initialImmediate') else
                               next((group for group in groups if group['attempts'] == 0 and group['deadline'] == deadline), None))
                    if pending is not None:
                        pending['ranges'] = self.__mergeRecoveryRanges(pending['ranges'], added)
                    else:
                        groupID = recovery.get('recentGroupSerial', 0)+1
                        recovery['recentGroupSerial'] = groupID
                        groups.append({'id': groupID, 'ranges': added, 'attempts': 0, 'deadline': deadline})
                self.__refreshRecentMetricLane(lane)
        lane = lanes.get('historical')
        if not historicalPresent:
            lanes.pop('historical', None)
        elif lane is None:
            lanes['historical'] = {'attempts': 0, 'deadline': now+(0 if immediate else 60)}
        elif immediate and lane['attempts'] == 0:
            lane['deadline'] = min(lane['deadline'], now)
        return cutoff

    @staticmethod
    def __refreshRecentMetricLane(lane):
        groups = lane['groups']
        first = groups[0] if len(groups) == 1 else min(groups, key=lambda group: (group['deadline'], group['id']))
        lane['attempts'] = first['attempts']
        lane['deadline'] = first['deadline']

    @staticmethod
    def __metricRecoveryRanges(ranges, mode, cutoff):
        if mode == 'recent':
            if ranges[0][0] >= cutoff:
                return ranges
            return [item if item[0] >= cutoff else [cutoff, item[1]] for item in ranges if item[1] >= cutoff]
        if ranges[-1][1] < cutoff:
            return ranges
        return [item if item[1] < cutoff else [item[0], cutoff-1] for item in ranges if item[0] < cutoff]

    def __queueMetricRecovery(self, symbol, recovery, wake = None, invalidate = True):
        requests = self.__fetchRequests
        deadline = wake
        if deadline is None:
            deadline = min(lane['deadline'] for lane in recovery['lanes'].values())
        serial = recovery['serial']
        if invalidate:
            serial = requests.get('recoverySerial', 0)+1
            requests['recoverySerial'] = serial
        recovery['deadline'] = deadline
        recovery['serial'] = serial
        heapq.heappush(requests['recoveryQueue'], (deadline, serial, symbol, 'metric'))

    def __scheduleMarketRecovery(self, symbol, target, ranges = None, immediate = False, metricRows = None):
        state = self.__marketData.get(symbol)
        if state is None or not state['collecting'][1] or getattr(self, '_Worker__shuttingDown', False):
            return
        ranges = self.__mergeRecoveryRanges(ranges, state[f'{target}s_dummyRanges'])
        if not ranges:
            return
        requests = self.__fetchRequests
        recoveries = requests.setdefault('recovery', {})
        key = (symbol, target)
        recovery = recoveries.get(key)
        if recovery is not None:
            previous = recovery['ranges']
            recovery['ranges'] = self.__mergeRecoveryRanges(recovery['ranges'], ranges)
            if target == 'metric':
                if recovery['ranges'] != previous:
                    good = subtractRangesFromRanges(state['metrics_availableRanges'], state['metrics_dummyRanges'])
                    self.__syncMetricRecoveryLanes(recovery, subtractRangesFromRanges(recovery['ranges'], good), time.time(), immediate)
                if recovery['lanes']:
                    wake = min(lane['deadline'] for lane in recovery['lanes'].values())
                    if wake < recovery['deadline']:
                        self.__queueMetricRecovery(symbol, recovery, wake)
            if target == 'metric' and metricRows is not None:
                recovery['metricFields'] = self.__summarizeMetricRecoveryRows(metricRows)
            return
        serial = requests.get('recoverySerial', 0)+1
        requests['recoverySerial'] = serial
        now = time.time()
        deadline = now+(0 if immediate else 60)
        recoveries[key] = {'ranges': ranges, 'attempts': 0, 'deadline': deadline, 'serial': serial}
        heapq.heappush(requests.setdefault('recoveryQueue', []), (deadline, serial, symbol, target))
        if target == 'metric':
            recovery = recoveries[key]
            self.__syncMetricRecoveryLanes(recovery, ranges, now, immediate)
            if metricRows is not None:
                recovery['metricFields'] = self.__summarizeMetricRecoveryRows(metricRows)
            self.__logMetricRecovery(symbol, 'registered', recovery, ranges, summary=recovery.get('metricFields'))

    def __confirmRecentMetricRecovery(self, symbol):
        recovery = self.__fetchRequests.get('recovery', {}).get((symbol, 'metric'))
        if recovery is None or getattr(self, '_Worker__shuttingDown', False):
            return
        state = self.__marketData[symbol]
        good = subtractRangesFromRanges(state['metrics_availableRanges'], state['metrics_dummyRanges'])
        remaining = subtractRangesFromRanges(recovery['ranges'], good)
        self.__syncMetricRecoveryLanes(recovery, remaining, time.time())
        if recovery['lanes']:
            deadline = min(lane['deadline'] for lane in recovery['lanes'].values())
            if deadline != recovery['deadline']:
                self.__queueMetricRecovery(symbol, recovery)

    def __scheduleAggTradeRestartRecovery(self, symbol, firstLiveOpenTS):
        state = self.__marketData[symbol]
        available = state['aggTrades_availableRanges']
        if not state['collecting'][1] or not available or getattr(self, '_Worker__shuttingDown', False):
            return
        # A fresh symbol has no persisted anchor. Its existing history discovery
        # remains responsible for the initial range instead of guessing a start.
        lastCoveredTS = max(end for begin, end in available)
        if firstLiveOpenTS <= lastCoveredTS+1:
            return
        ranges = self.__uncoveredFetchRanges(symbol, 'aggTrade', [[lastCoveredTS+1, firstLiveOpenTS-1]])
        if not ranges:
            return
        # Reuse the bounded recovery queue; do not dispatch beside an active
        # history request or mark unknown/no-trade minutes as valid data here.
        self.__scheduleMarketRecovery(symbol, 'aggTrade', ranges, immediate = True)
        # Normal registration remains visible when Update logs are disabled.
        print(f'[DATAMANAGER-MARKETDATAWORKER] AggTrade Restart Recovery: event=registered, symbol={symbol}, '
              f'rangeCount={len(ranges)}, rangeSample={ranges[:3]}')

    def __metricRecentRanges(self, symbol, firstLiveOpenTS = None):
        state = self.__marketData[symbol]
        available = state['metrics_availableRanges']
        if not state['collecting'][1] or not available:
            return []
        cutoff = auxiliaries.getNextIntervalTickTimestamp(intervalID=constants.KLINTERVAL_METRICS,
                    timestamp=int(time.time())-28*86400, mrktReg=None, nTicks=0)
        recentAvailable = [begin for begin, end in available if end >= cutoff]
        start = max(cutoff, min(recentAvailable) if recentAvailable else max(end for begin, end in available)+1)
        end = max(right for left, right in available)
        if firstLiveOpenTS is not None:
            end = max(end, firstLiveOpenTS-1)
        if start > end:
            return []
        return subtractRangesFromRanges([[start, end]],
                    subtractRangesFromRanges(available, state['metrics_dummyRanges']))

    def __scheduleMetricRecentRecovery(self, symbol, firstLiveOpenTS = None):
        state = self.__marketData[symbol]
        if not state['collecting'][1] or ('_metricRecoveryFirstLive' in state and state['_metricRecoveryFirstLive'] == firstLiveOpenTS):
            return
        state['_metricRecoveryFirstLive'] = firstLiveOpenTS
        ranges = self.__metricRecentRanges(symbol, firstLiveOpenTS)
        if ranges:
            self.__scheduleMarketRecovery(symbol, 'metric', ranges, immediate=True)

    def __logMetricRecoveryWait(self, symbol, recovery, reason, active):
        now = time.time()
        if now-recovery.get('lastWaitLog', 0) < 60:
            return
        recovery['lastWaitLog'] = now
        progress = [{name: request.get(name) for name in
                     ('type', 'queuedAt', 'ipcReceivedAt', 'processedAt', 'ipcRows', 'processedRows')}
                    for request in active]
        for item, request in zip(progress, active):
            item['queuedAge'] = now-request['queuedAt'] if 'queuedAt' in request else None
            item['rangeSample'] = request.get('fetchTargetRanges', [])[:3]
        self.__logMetricRecovery(symbol, 'waiting_'+reason, recovery, recovery['ranges'],
                                 summary={'activeProgress': progress})

    def __cancelMarketRecovery(self, symbols):
        for symbol in symbols:
            state = self.__marketData.get(symbol)
            if state is not None:
                state.pop('_metricRecoveryFirstLive', None)
        recoveries = self.__fetchRequests.get('recovery', {})
        for key in [key for key in recoveries if key[0] in symbols]:
            del recoveries[key]
        pending = self.__fetchRequests.get('recoveryQueue', [])
        pending[:] = [entry for entry in pending if (entry[2], entry[3]) in recoveries]
        heapq.heapify(pending)

    def __uncoveredFetchRanges(self, symbol, target, ranges):
        state = self.__marketData.get(symbol)
        if state is None:
            return []
        good = self.__mergeRecoveryRanges(subtractRangesFromRanges(state[f'{target}s_availableRanges'], state[f'{target}s_dummyRanges']))
        buffers = [state[f'_fetch_{target}s_{kind}']['data'] for kind in ('fill', 'refetch', 'import')]
        buffers.append(state[f'_stream_{target}s'][f'{target}s'])
        sourceIndex = COMMONDATAINDEXES['source'][target]
        for rows in buffers:
            good.extend([row[0], row[1]] for row in rows
                        if row[sourceIndex] not in _FORMATTEDDATATYPE_NOSAVE and
                        (target != 'metric' or all(value is not None for value in row[2:5])))
        return subtractRangesFromRanges(self.__mergeRecoveryRanges(ranges), self.__mergeRecoveryRanges(good))

    def __handleDataFetchFailure(self, requestID, failure):
        for target, active in self.__fetchRequests['active'].items():
            request = active.pop(requestID, None)
            if request is None:
                continue
            symbol = request['symbol']
            requested = request['fetchTargetRanges']
            pending = self.__fetchRequests['pending'][target]
            state = self.__marketData.get(symbol)
            parallelHistory = request.get('parallelHistory', False) or (target == 'metric' and any(
                other['symbol'] == symbol and other.get('parallelHistory', False) for other in active.values()))
            if symbol in pending and state is not None and not (request.get('parallelFill', False) or parallelHistory):
                first = state[f'{target}_firstOpenTS']
                streamFirst = state[f'_stream_{target}s']['firstOpenTS']
                if first is not None and streamFirst is not None:
                    pending.discard(symbol)
                    if first < streamFirst:
                        requested = self.__mergeRecoveryRanges(requested, [[first, streamFirst-1]])
            ranges = self.__uncoveredFetchRanges(symbol, target, requested)
            if target == 'metric' and 'recoverySerial' in request:
                recovery = self.__fetchRequests.get('recovery', {}).get((symbol, target), {'serial': request['recoverySerial']})
                self.__logMetricRecovery(symbol, 'request_failed', dict(recovery, mode=request.get('recoveryMode'),
                                         recentGroup=request.get('recentGroup'), recentRetry=request.get('recentRetry')),
                                         ranges, requestID, request.get('metricFields'))
            if ranges:
                self.__scheduleMarketRecovery(symbol, target, ranges)
                requests = self.__fetchRequests
                recovery = requests.get('recovery', {}).get((symbol, target))
                if recovery is not None:
                    if target == 'metric':
                        mode = request.get('recoveryMode')
                        cutoff = recovery['laneCutoff']
                        modes = (mode,) if mode in recovery['lanes'] else tuple(mode for mode in recovery['lanes']
                            if (ranges[-1][1] >= cutoff if mode == 'recent' else ranges[0][0] < cutoff))
                        now = time.time()
                        for mode in modes:
                            lane = recovery['lanes'][mode]
                            if mode == 'recent':
                                for group in lane['groups']:
                                    if ('recentRetry' in request and group is not request['recentRetry'] or
                                            'recentGroup' in request and group['id'] != request['recentGroup'] or
                                            'recentGroup' not in request and not any(
                                                left <= end and begin <= right for left, right in group['ranges'] for begin, end in ranges)):
                                        continue
                                    group['deadline'] = max(group['deadline'], now+self.__metricRecoveryDelay(mode, group['attempts']))
                                self.__refreshRecentMetricLane(lane)
                            else:
                                lane['deadline'] = max(lane['deadline'], now+self.__metricRecoveryDelay(mode, lane['attempts']))
                        if recovery['lanes']:
                            self.__queueMetricRecovery(symbol, recovery)
                    else:
                        deadline = time.time()+min(60*2**recovery['attempts'], 3600)
                        if recovery['deadline'] < deadline:
                            serial = requests.get('recoverySerial', 0)+1
                            requests['recoverySerial'] = serial
                            recovery.update(deadline=deadline, serial=serial)
                            heapq.heappush(requests['recoveryQueue'], (deadline, serial, symbol, target))
            self.__logger(message = f'History Fetch Failed: symbol={symbol}, target={target}, error={failure}, retryRanges={ranges}',
                          logType = 'Warning', color = 'light_yellow')
        self.__updateFetchStatus()

    def __dispatchMetricRecovery(self, symbol, recovery, ranges, now):
        requests = self.__fetchRequests
        state = self.__marketData[symbol]
        cutoff = self.__syncMetricRecoveryLanes(recovery, ranges, now)
        recovery['ranges'] = ranges
        lanes = recovery['lanes']
        recentLane = lanes.get('recent')
        historicalLane = lanes.get('historical')
        activeRequests = requests['active']['metric']
        active = [request for request in activeRequests.values() if request['symbol'] == symbol] if activeRequests else ()
        blocked = bool(active or state['_fetch_metrics_fill']['data'] or
                       state['_fetch_metrics_refetch']['data'] or state['_fetch_metrics_import']['data'])
        parallelHistory = (len(active) == 1 and active[0]['type'] == 'REFETCH' and
                           active[0].get('recoverySerial') == recovery.get('historicalSerial', recovery['serial']) and
                           active[0].get('recoveryMode') == 'historical' and
                           bool(active[0]['fetchTargetRanges']) and
                           all(end < cutoff for begin, end in active[0]['fetchTargetRanges']))
        occupied = None
        if not requests['pauseRequested'] and active and (parallelHistory or all(request['type'] == 'FILL' and request.get('automatic', False) for request in active)):
            occupied = [item for request in active for item in request['fetchTargetRanges']]
            fillBuffer = state['_fetch_metrics_fill']
            occupied.extend(fillBuffer['availableRanges'] or [[row[0], row[1]] for row in fillBuffer['data']])
            occupied.extend([row[0], row[1]] for row in state['_stream_metrics']['metrics']
                            if row[METRICINDEX_SOURCE] not in _FORMATTEDDATATYPE_NOSAVE and all(value is not None for value in row[2:5]))
            occupied = self.__mergeRecoveryRanges(occupied)
            blocked = bool(state['_fetch_metrics_refetch']['data'] or state['_fetch_metrics_import']['data'])
        group = None
        recentRanges = None
        if recentLane is not None and recentLane['deadline'] <= now:
            groups = recentLane['groups']
            if len(groups) == 1:
                group = groups[0]
                recentRanges = group['ranges'] if occupied is None else subtractRangesFromRanges(group['ranges'], occupied)
                if not recentRanges:
                    group = None
            else:
                for candidate in sorted(groups, key=lambda item: (item['deadline'], item['id'])):
                    if candidate['deadline'] > now:
                        break
                    available = candidate['ranges'] if occupied is None else subtractRangesFromRanges(candidate['ranges'], occupied)
                    if available:
                        group, recentRanges = candidate, available
                        break
        recentDue = group is not None
        historicalDue = historicalLane is not None and historicalLane['deadline'] <= now and occupied is None
        if blocked or requests['pauseRequested']:
            self.__logMetricRecoveryWait(symbol, recovery, 'active' if active else 'buffer' if blocked else 'pause', active)
        updated = False
        if (recentDue or historicalDue) and not blocked and not requests['pauseRequested']:
            mode = 'recent' if recentDue and (not historicalDue or not recovery.get('lastRecent', False)) else 'historical'
            recent = mode == 'recent'
            lane = group if recent else historicalLane
            laneRanges = recentRanges if recent else self.__metricRecoveryRanges(ranges, mode, cutoff)
            cursor = lane.get('nextTS', laneRanges[0][0])
            cycleEndTS = lane.get('cycleEndTS', laneRanges[-1][1]) if recent else laneRanges[-1][1]
            if len(laneRanges) == 1 and cursor <= laneRanges[0][0] and cycleEndTS >= laneRanges[0][1]:
                candidates = laneRanges
            else:
                candidates = [[max(begin, cursor), min(end, cycleEndTS)]
                              for begin, end in laneRanges if max(begin, cursor) <= min(end, cycleEndTS)]
            if not candidates:
                cycleEndTS = laneRanges[-1][1]
                candidates = laneRanges
            if len(candidates) == 1 and candidates[0][1]-candidates[0][0] < 86400:
                # Registration and commit replace range collections. Dispatch never
                # mutates them, so a bounded single range needs no duplicate lists.
                selected = candidates
            else:
                selected, remaining = [], 86400
                for begin, end in candidates:
                    if not remaining or len(selected) == 16:
                        break
                    right = min(end, begin+remaining-1)
                    selected.append([begin, right])
                    remaining -= right-begin+1
            params = {'symbol': symbol, 'target': 'metric', 'fetchTargetRanges': selected}
            if recent:
                params['recentRecovery'] = True
            requestID = self.__ipcA.sendFAR(targetProcess='BINANCEAPI', functionID='fetchData',
                functionParams=params, farrHandler=self.__farr_getDataFetchRequestResult)
            lane['attempts'] = min(lane['attempts']+1, 6)
            lane['deadline'] = now+self.__metricRecoveryDelay(mode, lane['attempts'])
            recovery.pop('initialImmediate', None)
            recovery['attempts'] = lane['attempts']
            recovery['mode'] = mode
            recovery['lastRecent'] = recent
            if recent:
                recovery['recentGroup'] = group['id']
                recovery['recentRetry'] = group
                if len(recentLane['groups']) == 1:
                    recentLane['attempts'] = lane['attempts']
                    recentLane['deadline'] = lane['deadline']
                else:
                    self.__refreshRecentMetricLane(recentLane)
            else:
                recovery.pop('recentGroup', None)
                recovery.pop('recentRetry', None)
            if requestID is not None:
                request = {'symbol': symbol, 'type': 'REFETCH', 'fetchedRanges': [], 'fetchTargetRanges': selected,
                           'recoverySerial': recovery['serial'], 'queuedAt': now, 'recoveryMode': mode,
                           'parallelFill': occupied is not None and not parallelHistory, 'parallelHistory': parallelHistory}
                if recent:
                    request['recentGroup'] = group['id']
                    request['recentRetry'] = group
                requests['active']['metric'][requestID] = request
                if not recent:
                    recovery['historicalSerial'] = request['recoverySerial']
                self.__logMetricRecovery(symbol, 'dispatch' if lane['attempts'] == 1 else 'still_missing_dispatch',
                    recovery, selected, requestID, {'fields': recovery.get('metricFields'),
                    'parallelFill': request['parallelFill'], 'parallelHistory': parallelHistory})
                if recent and selected[-1][1] >= cycleEndTS:
                    lane.pop('nextTS', None)
                    lane.pop('cycleEndTS', None)
                else:
                    lane['nextTS'] = selected[-1][1]+1
                    if recent:
                        lane['cycleEndTS'] = cycleEndTS
                updated = True
            else:
                self.__logMetricRecovery(symbol, 'dispatch_failed', recovery, selected)
                self.__logger(message=f'History Recovery Dispatch Failed: symbol={symbol}, target=metric; retry scheduled',
                              logType='Warning', color='light_yellow')
        wake = recentLane['deadline'] if historicalLane is None else historicalLane['deadline'] if recentLane is None else min(recentLane['deadline'], historicalLane['deadline'])
        self.__queueMetricRecovery(symbol, recovery, max(now+1, wake), invalidate=False)
        return updated

    def __dispatchMarketRecoveries(self):
        requests = self.__fetchRequests
        recoveries = requests.setdefault('recovery', {})
        pending = requests.setdefault('recoveryQueue', [])
        if getattr(self, '_Worker__shuttingDown', False):
            recoveries.clear()
            pending.clear()
            return False
        if not getattr(self, '_Worker__binanceFetchReady', True):
            return False
        now = time.time()
        updated = False
        # Bound Each Tick By Due Entries, Without Scanning The Market Symbol Set.
        for unused in range(4):
            if not pending or now < pending[0][0]:
                break
            deadline, serial, symbol, target = heapq.heappop(pending)
            key = (symbol, target)
            recovery = recoveries.get(key)
            if recovery is None or recovery['serial'] != serial:
                continue
            state = self.__marketData.get(symbol)
            if state is None or not state['collecting'][1]:
                del recoveries[key]
                continue
            dummy = state[f'{target}s_dummyRanges']
            if target == 'metric' and recovery['ranges'] == dummy:
                # Recovery ranges are already normalized. Persisted good data
                # excludes dummy, so it cannot remove anything from this set.
                ranges = recovery['ranges']
            else:
                ranges = self.__mergeRecoveryRanges(recovery['ranges'], dummy)
                good = subtractRangesFromRanges(ranges1 = state[f'{target}s_availableRanges'], ranges2 = dummy)
                ranges = subtractRangesFromRanges(ranges1 = ranges, ranges2 = good)
            if not ranges:
                if target == 'metric':
                    self.__logMetricRecovery(symbol, 'recovered', recovery, ranges, summary=recovery.get('metricFields'))
                del recoveries[key]
                continue
            if target == 'metric':
                updated = self.__dispatchMetricRecovery(symbol, recovery, ranges, now) or updated
                continue
            blocked = any(request['symbol'] == symbol for request in requests['active'][target].values())
            blocked = blocked or any(state[f'_fetch_{target}s_{kind}']['data'] for kind in ('fill', 'refetch', 'import'))
            if not blocked and not requests['pauseRequested']:
                selected, remaining = [], 86400
                cursor = recovery.get('nextTS', ranges[0][0])
                candidates = [[max(begin, cursor), end] for begin, end in ranges if cursor <= end]
                if not candidates:
                    candidates = ranges
                for begin, end in candidates:
                    if not remaining or len(selected) == 16:
                        break
                    right = min(end, begin+remaining-1)
                    selected.append([begin, right])
                    remaining -= right-begin+1
                params = {'symbol': symbol, 'target': target, 'fetchTargetRanges': selected}
                requestID = self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI', functionID = 'fetchData',
                                               functionParams = params,
                                               farrHandler = self.__farr_getDataFetchRequestResult)
                recovery['attempts'] = min(recovery['attempts']+1, 6)
                if requestID is not None:
                    requests['active'][target][requestID] = {'symbol': symbol, 'type': 'REFETCH', 'fetchedRanges': [], 'fetchTargetRanges': selected}
                    recovery['nextTS'] = selected[-1][1]+1
                    updated = True
                else:
                    self.__logger(message = f'History Recovery Dispatch Failed: symbol={symbol}, target={target}; retry scheduled',
                                  logType = 'Warning', color = 'light_yellow')
            recovery['ranges'] = ranges
            recovery['deadline'] = now+min(60*2**recovery['attempts'], 3600)
            heapq.heappush(pending, (recovery['deadline'], serial, symbol, target))
        return updated

    def __pp_sendFetchRequests(self):
        #[1]: Instances
        md    = self.__marketData
        fReqs = self.__fetchRequests
        func_sendFAR = self.__ipcA.sendFAR

        #[2]: Dispatch Fetch Requests To BINANCEAPI
        if getattr(self, '_Worker__shuttingDown', False):
            self.__dispatchMarketRecoveries()
            return
        if not getattr(self, '_Worker__binanceFetchReady', True):
            return
        for symbol in fReqs['pending']['metric']:
            state = md.get(symbol)
            if state is not None:
                self.__scheduleMetricRecentRecovery(symbol, state['_stream_metrics']['firstOpenTS'])
        fStatus_updated = self.__dispatchMarketRecoveries()
        if fReqs['pauseRequested']:
            return
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            #[2-1]: Instances
            fReqs_pending = fReqs['pending'][target]
            fReqs_active  = fReqs['active'][target]
            deferred = set()

            #[2-2]: Dispatch Fetch Requests To BINANCEAPI
            for symbol in fReqs_pending:
                #[2-2-1]: Instances
                md_symbol    = md.get(symbol)
                if md_symbol is None or not md_symbol['collecting'][1]:
                    continue
                if any(request['symbol'] == symbol for request in fReqs_active.values()):
                    deferred.add(symbol)
                    continue
                aRanges      = md_symbol[f'{target}s_availableRanges']
                firstOpenTS  = md_symbol[f'{target}_firstOpenTS']
                sFirstOpenTS = md_symbol[f'_stream_{target}s']['firstOpenTS']
                self.__scheduleMarketRecovery(symbol, target, md_symbol[f'{target}s_dummyRanges'])
                if firstOpenTS is None or sFirstOpenTS is None:
                    deferred.add(symbol)
                    continue

                #[2-2-2]: Determine Fetch Target Ranges
                ftRanges = None
                if not aRanges:
                    if firstOpenTS < sFirstOpenTS: 
                        ftRanges = [(firstOpenTS, sFirstOpenTS-1),]
                else:
                    ftRanges = []
                    if firstOpenTS < aRanges[0][0]: ftRanges.append((firstOpenTS, aRanges[0][0]-1))
                    for drIndex in range (len(aRanges)-1):
                        dr_this = aRanges[drIndex]
                        dr_next = aRanges[drIndex+1]
                        ftRanges.append((dr_this[1]+1, dr_next[0]-1))
                    if aRanges[-1][1]+1 < sFirstOpenTS: ftRanges.append((aRanges[-1][1]+1, sFirstOpenTS-1))
                if not ftRanges: continue

                #[2-2-3]: Dispatch Fetch Request
                dispatchRID = func_sendFAR(targetProcess  = 'BINANCEAPI', 
                                           functionID     = 'fetchData', 
                                           functionParams = {'symbol':            symbol,
                                                             'target':            target,
                                                             'fetchTargetRanges': ftRanges}, 
                                           farrHandler = self.__farr_getDataFetchRequestResult)
                if dispatchRID is not None:
                    fReqs_active[dispatchRID] = {'symbol': symbol, 'type': 'FILL', 'fetchedRanges': [], 'fetchTargetRanges': ftRanges}
                    if target == 'metric':
                        fReqs_active[dispatchRID]['queuedAt'] = time.time()
                        fReqs_active[dispatchRID]['automatic'] = True
                    fStatus_updated = True
                else:
                    self.__logger(message = f'History Fetch Dispatch Failed: symbol={symbol}, target={target}; retry scheduled',
                                  logType = 'Warning', color = 'light_yellow')
                self.__scheduleMarketRecovery(symbol, target, ftRanges)

            #[2-3]: Clear Pending Queues
            fReqs_pending.clear()
            fReqs_pending.update(deferred)

        #[3]: Fetch Status Update Announcement
        if fStatus_updated:
            self.__updateFetchStatus()
    #Periodic Processes END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------




    
    #Task Handlers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __th_initialDBRead(self, task):
        #[1]: Instances
        cSymbols = self.__collectingSymbols
        md       = self.__marketData
        pgConn   = self.__pgConn_write
        pgCursor = self.__pgCursor_write
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT

        #[2]: PostgreSQL Conenction
        if pgConn is None:
            return

        #[3]: Check Tables & Create If Needed
        #---[3-1]: Activate TimescaleDB Extension
        pgCursor.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")

        #---[3-2]: Get Current Tables
        pgCursor.execute("""SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema(); """)
        tablesInDB = set(fetchedElement[0] for fetchedElement in pgCursor.fetchall())

        #---[3-3]: Tables Check & Creation
        for tableName in ('descriptors', 'klines', 'depths', 'aggtrades', 'metrics'):
            #[3-3-1]: If The Table Exists, Continue
            if tableName in tablesInDB: continue
            
            #[3-3-2]: Descriptor Table 
            if tableName == 'descriptors': 
                pgCursor.execute("""CREATE TABLE descriptors
                                    (
                                    symbol                      TEXT PRIMARY KEY, 
                                    contractType                TEXT,
                                    precisions                  JSONB, 
                                    baseasset                   TEXT, 
                                    quoteasset                  TEXT,
                                    kline_firstopents           BIGINT,
                                    depth_firstopents           BIGINT,
                                    aggtrade_firstopents        BIGINT,
                                    metric_firstopents          BIGINT,
                                    klines_availableranges      JSONB,
                                    depths_availableranges      JSONB,
                                    aggtrades_availableranges   JSONB,
                                    metrics_availableranges     JSONB,
                                    klines_dummyranges          JSONB,
                                    depths_dummyranges          JSONB,
                                    aggtrades_dummyranges       JSONB,
                                    metrics_dummyranges         JSONB
                                    )
                                    """)
                
            #[3-3-3]: Klines Table (TimescaleDB)
            elif tableName == 'klines':  
                pgCursor.execute("""CREATE TABLE klines 
                                    (
                                    time        TIMESTAMPTZ NOT NULL,
                                    symbol      TEXT NOT NULL,
                                    t_open      BIGINT, 
                                    t_close     BIGINT, 
                                    p_open      DOUBLE PRECISION, 
                                    p_high      DOUBLE PRECISION, 
                                    p_low       DOUBLE PRECISION, 
                                    p_close     DOUBLE PRECISION, 
                                    ntrades     INTEGER, 
                                    v           DOUBLE PRECISION, 
                                    q           DOUBLE PRECISION, 
                                    v_tb        DOUBLE PRECISION, 
                                    q_tb        DOUBLE PRECISION, 
                                    ktype       INTEGER,
                                    PRIMARY KEY (time, symbol)
                                    )
                                    """)
                #TimescaleDB Conversion
                pgCursor.execute("SELECT create_hypertable('klines', 'time');")
                #Add Search Index
                pgCursor.execute("CREATE INDEX idx_klines_symbol_time ON klines (symbol, time DESC);")
                #Activate Compression
                pgCursor.execute("ALTER TABLE klines SET (timescaledb.compress, timescaledb.compress_segmentby = 'symbol', timescaledb.compress_orderby = 'time DESC');")
                pgCursor.execute("SELECT add_compression_policy('klines', INTERVAL '7 days');")
                
            #[3-3-4]: Depths Table (TimescaleDB)
            elif tableName == 'depths':
                pgCursor.execute("""CREATE TABLE depths 
                                    (
                                    time        TIMESTAMPTZ NOT NULL,
                                    symbol      TEXT NOT NULL,
                                    t_open      BIGINT, 
                                    t_close     BIGINT, 
                                    bids5       DOUBLE PRECISION, 
                                    bids4       DOUBLE PRECISION, 
                                    bids3       DOUBLE PRECISION, 
                                    bids2       DOUBLE PRECISION, 
                                    bids1       DOUBLE PRECISION, 
                                    bids0       DOUBLE PRECISION, 
                                    asks0       DOUBLE PRECISION, 
                                    asks1       DOUBLE PRECISION, 
                                    asks2       DOUBLE PRECISION, 
                                    asks3       DOUBLE PRECISION, 
                                    asks4       DOUBLE PRECISION, 
                                    asks5       DOUBLE PRECISION, 
                                    dtype       INTEGER,
                                    PRIMARY KEY (time, symbol)
                                    )
                                    """)
                #TimescaleDB Conversion
                pgCursor.execute("SELECT create_hypertable('depths', 'time');")
                #Add Search Index
                pgCursor.execute("CREATE INDEX idx_depths_symbol_time ON depths (symbol, time DESC);")
                #Activate Compression
                pgCursor.execute("ALTER TABLE depths SET (timescaledb.compress, timescaledb.compress_segmentby = 'symbol', timescaledb.compress_orderby = 'time DESC');")
                pgCursor.execute("SELECT add_compression_policy('depths', INTERVAL '7 days');")
                
            #[3-3-5]: AggTrades Table (TimescaleDB)
            elif tableName == 'aggtrades':  
                pgCursor.execute("""CREATE TABLE aggtrades 
                                    (
                                    time          TIMESTAMPTZ NOT NULL,
                                    symbol        TEXT NOT NULL,
                                    t_open        BIGINT, 
                                    t_close       BIGINT, 
                                    quantity_buy  DOUBLE PRECISION, 
                                    quantity_sell DOUBLE PRECISION, 
                                    ntrades_buy   DOUBLE PRECISION, 
                                    ntrades_sell  DOUBLE PRECISION, 
                                    notional_buy  DOUBLE PRECISION, 
                                    notional_sell DOUBLE PRECISION,
                                    attype        INTEGER,
                                    PRIMARY KEY   (time, symbol)
                                    )
                                    """)
                #TimescaleDB Conversion
                pgCursor.execute("SELECT create_hypertable('aggtrades', 'time');")
                #Add Search Index
                pgCursor.execute("CREATE INDEX idx_aggtrades_symbol_time ON aggtrades (symbol, time DESC);")
                #Activate Compression
                pgCursor.execute("ALTER TABLE aggtrades SET (timescaledb.compress, timescaledb.compress_segmentby = 'symbol', timescaledb.compress_orderby = 'time DESC');")
                pgCursor.execute("SELECT add_compression_policy('aggtrades', INTERVAL '7 days');")
                
            #[3-3-5]: Metrics Table (TimescaleDB)
            elif tableName == 'metrics':  
                pgCursor.execute("""CREATE TABLE metrics 
                                    (
                                    time                TIMESTAMPTZ NOT NULL,
                                    symbol              TEXT NOT NULL,
                                    t_open              BIGINT, 
                                    t_close             BIGINT, 
                                    open_interest       DOUBLE PRECISION, 
                                    open_interest_value DOUBLE PRECISION, 
                                    long_short_ratio    DOUBLE PRECISION,
                                    mtype               INTEGER,
                                    PRIMARY KEY         (time, symbol)
                                    )
                                    """)
                #TimescaleDB Conversion
                pgCursor.execute("SELECT create_hypertable('metrics', 'time');")
                #Add Search Index
                pgCursor.execute("CREATE INDEX idx_metrics_symbol_time ON metrics (symbol, time DESC);")
                #Activate Compression
                pgCursor.execute("ALTER TABLE metrics SET (timescaledb.compress, timescaledb.compress_segmentby = 'symbol', timescaledb.compress_orderby = 'time DESC');")
                pgCursor.execute("SELECT add_compression_policy('metrics', INTERVAL '7 days');")

        # Install/migrate atomically; a failure leaves the original policies active.
        pgCursor.execute('SAVEPOINT market_compression_gate')
        try:
            self.__installStorageCompressionGate(pgCursor)
        except Exception as error:
            pgCursor.execute('ROLLBACK TO SAVEPOINT market_compression_gate')
            self.__logger(message=f'Market Compression Gate Installation Failed; Original Policies Preserved: {error}',
                          logType='Warning', color='light_red')
        finally:
            pgCursor.execute('RELEASE SAVEPOINT market_compression_gate')

        #---[3-4]: Commit Changes
        pgConn.commit()

        #[4]: Read From DB
        db_descriptors  = reader.readDescriptors(pgCursor)
        baseSubscribers = self.__baseSubscribers
        for symbol, descriptor in db_descriptors.items():
            contractType              = descriptor['contractType']
            precisions                = descriptor['precisions']
            baseAsset                 = descriptor['baseAsset']
            quoteAsset                = descriptor['quoteAsset']
            kline_firstOpenTS         = descriptor['kline_firstOpenTS']
            depth_firstOpenTS         = descriptor['depth_firstOpenTS']
            aggTrade_firstOpenTS      = descriptor['aggTrade_firstOpenTS']
            metric_firstOpenTS        = descriptor['metric_firstOpenTS']
            klines_availableRanges    = descriptor['klines_availableRanges']
            depths_availableRanges    = descriptor['depths_availableRanges']
            aggTrades_availableRanges = descriptor['aggTrades_availableRanges']
            metrics_availableRanges   = descriptor['metrics_availableRanges']
            klines_dummyRanges        = descriptor['klines_dummyRanges']
            depths_dummyRanges        = descriptor['depths_dummyRanges']
            aggTrades_dummyRanges     = descriptor['aggTrades_dummyRanges']
            metrics_dummyRanges       = descriptor['metrics_dummyRanges']
            coll = cSymbols.get(symbol, None)
            if coll is None:
                collStrm = False
                collHist = False
            else:
                collStrm = coll['collectingStream']
                collHist = coll['collectingHistorical']
            md[symbol] = {'contractType':              contractType,
                          'precisions':                precisions,
                          'baseAsset':                 baseAsset,
                          'quoteAsset':                quoteAsset,
                          'kline_firstOpenTS':         kline_firstOpenTS,
                          'depth_firstOpenTS':         depth_firstOpenTS,
                          'aggTrade_firstOpenTS':      aggTrade_firstOpenTS,
                          'metric_firstOpenTS':        metric_firstOpenTS,
                          'klines_availableRanges':    klines_availableRanges,
                          'depths_availableRanges':    depths_availableRanges,
                          'aggTrades_availableRanges': aggTrades_availableRanges,
                          'metrics_availableRanges':   metrics_availableRanges,
                          'klines_dummyRanges':        klines_dummyRanges,
                          'depths_dummyRanges':        depths_dummyRanges,
                          'aggTrades_dummyRanges':     aggTrades_dummyRanges,
                          'metrics_dummyRanges':       metrics_dummyRanges,
                          'collecting':                (collStrm, collHist),
                          'info_server':               None,
                          '_stream_klines':            {'klines':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                          '_stream_depths':            {'depths':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                          '_stream_aggTrades':         {'aggTrades': list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                          '_stream_metrics':           {'metrics':   list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                          '_fetch_klines_fill':        {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                          '_fetch_klines_refetch':     {'data': list(), 'availableRanges': None},
                          '_fetch_klines_import':      {'data': list(), 'availableRanges': None},
                          '_fetch_depths_fill':        {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                          '_fetch_depths_refetch':     {'data': list(), 'availableRanges': None},
                          '_fetch_depths_import':      {'data': list(), 'availableRanges': None},
                          '_fetch_aggTrades_fill':     {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                          '_fetch_aggTrades_refetch':  {'data': list(), 'availableRanges': None},
                          '_fetch_aggTrades_import':   {'data': list(), 'availableRanges': None},
                          '_fetch_metrics_fill':       {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                          '_fetch_metrics_refetch':    {'data': list(), 'availableRanges': None},
                          '_fetch_metrics_import':     {'data': list(), 'availableRanges': None},
                          '_subscribers':              baseSubscribers.copy()}
            if collHist:
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    if md[symbol][f'{target}s_dummyRanges']:
                        self.__scheduleMarketRecovery(symbol, target, md[symbol][f'{target}s_dummyRanges'])
                self.__scheduleMetricRecentRecovery(symbol)
        print(f"     * {len(md)} Currencies Data Imported!")

        #[5]: Announce The Market (Currency) Info
        md_announce = {symbol: {k: v for k, v in data.items() if k in _MARKETDATA_ANNOUNCEMENT_KEYS} for symbol, data in md.items()}
        for processName in self.__recipients:
            func_sendPRDEDIT(targetProcess = processName,
                             prdAddress    = 'CURRENCIES',
                             prdContent    = md_announce)

        #[6]: Collecting Symbols Save
        self.__saveCollectingSymbolsList()

        #[7]: Initial Task Completion Flag
        self.__initialTaskComplete = True
       
    def __th_setMarketDataCollection(self, task):
        #[1]: Instances
        md               = self.__marketData
        fReqs            = self.__fetchRequests
        fReqs_pending    = fReqs['pending']
        fReqs_active     = fReqs['active']
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR
        func_sendFARR    = self.__ipcA.sendFARR
        tParams = task['params']
        symbols            = tParams['symbols']
        collStrm, collHist = tParams['mode']
        if not collStrm and collHist:
            collHist = False
        mode = (collStrm, collHist)
        
        #[2]: Symbols Check
        symbols_updated = []
        modes_prev      = dict()
        for symbol in symbols:
            #[2-1]: Instance
            md_symbol = md.get(symbol, None)
            if md_symbol is None:               continue
            if md_symbol['collecting'] == mode: continue

            #[2-2]: Update
            modes_prev[symbol] = md_symbol['collecting']
            md_symbol['collecting'] = mode
            symbols_updated.append(symbol)

            #[2-3]: Update Announcement
            prdEdit_prdAddress = ('CURRENCIES', symbol, 'collecting')
            far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': ('collecting',)}]}
            for procName in md_symbol['_subscribers']:
                func_sendPRDEDIT(targetProcess = procName, 
                                 prdAddress    = prdEdit_prdAddress, 
                                 prdContent    = mode)
                func_sendFAR(targetProcess  = procName, 
                             functionID     = 'onCurrenciesUpdate',
                             functionParams = far_functionParams, 
                             farrHandler    = None)

        #[3]: Configuration Update
        if symbols_updated:
            cSymbols = self.__collectingSymbols
            updates_ba = []
            for symbol in symbols_updated:
                cSymbols[symbol] = {'collectingStream':     collStrm,
                                    'collectingHistorical': collHist}
                updates_ba.append((symbol, collStrm, collHist))
            func_sendFAR(targetProcess  = 'BINANCEAPI', 
                         functionID     = 'onSymbolCollectionUpdate',
                         functionParams = {'updates': updates_ba}, 
                         farrHandler    = None)
            self.__saveCollectingSymbolsList()

        #[4]: Stream Variables Reset (If Not Collecting Stream Anymore)
        if not collStrm:
            for symbol in symbols_updated:
                md_symbol = md[symbol]
                md_symbol['_stream_klines']['klines'].clear()
                md_symbol['_stream_klines']['ranges'].clear()
                md_symbol['_stream_klines']['firstOpenTS'] = None
                md_symbol['_stream_klines']['lastOpenTS']  = None
                md_symbol['_stream_depths']['depths'].clear()
                md_symbol['_stream_depths']['ranges'].clear()
                md_symbol['_stream_depths']['firstOpenTS'] = None
                md_symbol['_stream_depths']['lastOpenTS']  = None
                md_symbol['_stream_aggTrades']['aggTrades'].clear()
                md_symbol['_stream_aggTrades']['ranges'].clear()
                md_symbol['_stream_aggTrades']['firstOpenTS'] = None
                md_symbol['_stream_aggTrades']['lastOpenTS']  = None
                md_symbol['_stream_metrics']['metrics'].clear()
                md_symbol['_stream_metrics']['ranges'].clear()
                md_symbol['_stream_metrics']['firstOpenTS'] = None
                md_symbol['_stream_metrics']['lastOpenTS']  = None

        #[5]: Requests Update & Dispatch
        for symbol in symbols_updated:
            md_symbol = md[symbol]
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                if collHist:
                    self.__scheduleMarketRecovery(symbol, target, md_symbol[f'{target}s_dummyRanges'])
                    if target == 'metric':
                        self.__scheduleMetricRecentRecovery(symbol, md_symbol['_stream_metrics']['firstOpenTS'])
                    (collStrm_prev, collHist_prev) = modes_prev[symbol]
                    if collHist_prev:                                          continue
                    if md_symbol[f'_stream_{target}s']['firstOpenTS'] is None: continue
                    fReqs_pending[target].add(symbol)

        #[6]: Fetch Requests Clearing & Status Update
        if not collHist:
            symbols_set = set(symbols_updated)
            self.__cancelMarketRecovery(symbols_set)
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                for rID in [rID for rID, request in fReqs_active[target].items() if request['symbol'] in symbols_set]:
                    del fReqs_active[target][rID]
                fReqs_pending[target] -= symbols_set
            self.__updateFetchStatus()

        #[7]: Return Result
        nSymbols_updated = len(symbols_updated)
        if   nSymbols_updated == 0: fResult = {'result': False, 'message': f"No Collection Flags Were Updated"}
        elif nSymbols_updated == 1: fResult = {'result': True,  'message': f"Successfully Updated Collection Flag For {symbols_updated[0]}! ({len(symbols)} Requested)"}
        else:                       fResult = {'result': True,  'message': f"Successfully Updated Collection Flags For {nSymbols_updated} Symbols! ({len(symbols)} Requested)"}
        func_sendFARR(targetProcess  = task['requester'], 
                      functionResult = fResult, 
                      requestID      = task['requestID'],
                      complete       = True)

    def __th_registerCurrency(self, task):
        #[1]: Instances
        cSymbols  = self.__collectingSymbols
        pgConn    = self.__pgConn_write
        pgCursor  = self.__pgCursor_write
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR
        tParams = task['params']
        symbol = tParams['symbol']
        info   = tParams['info']

        #[2]: Market Data
        md_symbol = self.__marketData.get(symbol, None)
        
        #[3]: New Symbol
        if md_symbol is None:
            #[3-1]: Symbol Market Data
            coll = cSymbols.get(symbol, None)
            if coll is None:
                collStrm = False
                collHist = False
            else:
                collStrm = coll['collectingStream']
                collHist = coll['collectingHistorical']
            md_symbol = {'precisions':                {'price':    info['pricePrecision'], 
                                                       'quantity': info['quantityPrecision'], 
                                                       'quote':    info['quotePrecision']},
                         'contractType':              info['contractType'],
                         'baseAsset':                 info['baseAsset'],
                         'quoteAsset':                info['quoteAsset'],
                         'kline_firstOpenTS':         None,
                         'depth_firstOpenTS':         None,
                         'aggTrade_firstOpenTS':      None,
                         'metric_firstOpenTS':        None,
                         'klines_availableRanges':    None,
                         'depths_availableRanges':    None,
                         'aggTrades_availableRanges': None,
                         'metrics_availableRanges':   None,
                         'klines_dummyRanges':        None,
                         'depths_dummyRanges':        None,
                         'aggTrades_dummyRanges':     None,
                         'metrics_dummyRanges':       None,
                         'collecting':                (collStrm, collHist),
                         'info_server':               info,
                         '_stream_klines':            {'klines':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                         '_stream_depths':            {'depths':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                         '_stream_aggTrades':         {'aggTrades': list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                         '_stream_metrics':           {'metrics':   list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None},
                         '_fetch_klines_fill':        {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                         '_fetch_klines_refetch':     {'data': list(), 'availableRanges': None},
                         '_fetch_klines_import':      {'data': list(), 'availableRanges': None},
                         '_fetch_depths_fill':        {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                         '_fetch_depths_refetch':     {'data': list(), 'availableRanges': None},
                         '_fetch_depths_import':      {'data': list(), 'availableRanges': None},
                         '_fetch_aggTrades_fill':     {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                         '_fetch_aggTrades_refetch':  {'data': list(), 'availableRanges': None},
                         '_fetch_aggTrades_import':   {'data': list(), 'availableRanges': None},
                         '_fetch_metrics_fill':       {'data': list(), 'availableRanges': None, 'dummyRanges': None},
                         '_fetch_metrics_refetch':    {'data': list(), 'availableRanges': None},
                         '_fetch_metrics_import':     {'data': list(), 'availableRanges': None},
                         '_subscribers':              self.__baseSubscribers.copy()}
            self.__marketData[symbol] = md_symbol

            #[3-2]: DB Update
            pgQuery = """INSERT INTO descriptors 
                         (
                          symbol, 
                          contractType,
                          precisions, 
                          baseAsset, 
                          quoteAsset, 
                          kline_firstOpenTS, 
                          depth_firstOpenTS, 
                          aggTrade_firstOpenTS, 
                          metric_firstOpenTS, 
                          klines_availableRanges,
                          depths_availableRanges,
                          aggTrades_availableRanges,
                          metrics_availableRanges,
                          klines_dummyRanges,
                          depths_dummyRanges,
                          aggTrades_dummyRanges,
                          metrics_dummyRanges
                         ) 
                         VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """
            try:
                params = (symbol, 
                          md_symbol['contractType'], 
                          json.dumps(md_symbol['precisions']) if md_symbol['precisions'] is not None else None, 
                          md_symbol['baseAsset'], 
                          md_symbol['quoteAsset'], 
                          md_symbol['kline_firstOpenTS'], 
                          md_symbol['depth_firstOpenTS'], 
                          md_symbol['aggTrade_firstOpenTS'], 
                          md_symbol['metric_firstOpenTS'], 
                          json.dumps(md_symbol['klines_availableRanges'])    if md_symbol['klines_availableRanges']    is not None else None,
                          json.dumps(md_symbol['depths_availableRanges'])    if md_symbol['depths_availableRanges']    is not None else None,
                          json.dumps(md_symbol['aggTrades_availableRanges']) if md_symbol['aggTrades_availableRanges'] is not None else None,
                          json.dumps(md_symbol['metrics_availableRanges'])   if md_symbol['metrics_availableRanges']   is not None else None,
                          json.dumps(md_symbol['klines_dummyRanges'])        if md_symbol['klines_dummyRanges']        is not None else None,
                          json.dumps(md_symbol['depths_dummyRanges'])        if md_symbol['depths_dummyRanges']        is not None else None,
                          json.dumps(md_symbol['aggTrades_dummyRanges'])     if md_symbol['aggTrades_dummyRanges']     is not None else None,
                          json.dumps(md_symbol['metrics_dummyRanges'])       if md_symbol['metrics_dummyRanges']       is not None else None
                          )
                pgCursor.execute(pgQuery, params)
                pgConn.commit()
            except Exception as e:
                pgConn.rollback()
                self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Register A New Currency\n"
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"
                                         ), 
                              logType = 'Error', 
                              color   = 'light_red')

            #[3-3]: Announce The Symbol Market Data
            md_symbol_announce = {k: md_symbol[k] for k in _MARKETDATA_ANNOUNCEMENT_KEYS}
            prdEdit_prdAddress = ('CURRENCIES', symbol)
            far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': '_ADDED'},]}
            for procName in md_symbol['_subscribers']:
                func_sendPRDEDIT(targetProcess = procName, 
                                 prdAddress    = prdEdit_prdAddress, 
                                 prdContent    = md_symbol_announce)
                func_sendFAR(targetProcess  = procName, 
                             functionID     = 'onCurrenciesUpdate', 
                             functionParams = far_functionParams, 
                             farrHandler    = None)
                
            #[3-4]: Update & Save Collecting Symbols List
            self.__collectingSymbols[symbol] = {'collectingStream':     md_symbol['collecting'][0],
                                                'collectingHistorical': md_symbol['collecting'][1]}
            self.__saveCollectingSymbolsList()

        #[4]: Symbol already exists within the database
        else:
            #[4-1]: Update Server Information
            md_symbol['info_server'] = info

            #[4-2]: Updates Check
            updated = set()
            #---[4-2-1]: Precisions - 0b1
            if md_symbol['precisions'] is None:
                updated.add('precisions')
            else:
                md_symbol_precisions = md_symbol['precisions']
                for pType in ('price', 'quantity', 'quote'):
                    p_prev = md_symbol_precisions[pType]
                    p_new  = info[f'{pType}Precision']
                    if p_prev != p_new:
                        md_symbol_precisions[pType] = p_new
                        updated.add('precisions')

            #[4-3]: DB Update
            try:
                #[4-3-1]: Precisions
                if 'precisions' in updated:
                    pgQuery = "UPDATE descriptors SET precisions = %s WHERE symbol = %s"
                    params  = (json.dumps(md_symbol['precisions']), 
                               symbol)
                    pgCursor.execute(pgQuery, params)
                #[4-3-2]: Finally, Commit
                if updated:
                    pgConn.commit()
            except Exception as e:
                pgConn.rollback()
                self.__logger(message = (f"An Unexpected Error Occurred While Attempting Update DB On Market Currency Data Update\n"
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"
                                         ), 
                              logType = 'Error', 
                              color   = 'light_red')

            #[4-4]: Announce the updated info
            updatedIDs         = ('info_server',)+tuple(updated)
            far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': (updatedID,)} for updatedID in updatedIDs]}
            for procName in md_symbol['_subscribers']:
                for updatedID in updatedIDs:
                    func_sendPRDEDIT(targetProcess = procName, 
                                    prdAddress    = ('CURRENCIES', symbol, updatedID), 
                                    prdContent    = md_symbol[updatedID])
                func_sendFAR(targetProcess  = procName, 
                             functionID     = 'onCurrenciesUpdate',
                             functionParams = far_functionParams, 
                             farrHandler    = None)
                
        #[5]: Send First Open Timestamps Search Requests
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            if md_symbol[f'{target}_firstOpenTS'] is not None: continue
            func_sendFAR(targetProcess  = 'BINANCEAPI', 
                         functionID     = 'getFirstOpenTS', 
                         functionParams = {'symbol': symbol, 
                                           'target': target},
                         farrHandler    = self.__farr_getFirstOpenTS)

    def __th_onCurrencyInfoUpdate(self, task):
        #[1]: Instances
        tParams = task['params']
        symbol      = tParams['symbol']
        infoUpdates = tParams['infoUpdates']
        md_symbol        = self.__marketData[symbol]
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR
        baseAddress_prd = ('CURRENCIES', symbol, 'info_server')
        baseAddress_far = ('info_server',)
        
        #[2]: Market Currency Data Update & Announcement
        for infoUpdate in infoUpdates:
            #[2-1]: Instances
            updateID    = infoUpdate['id']
            updateValue = infoUpdate['value']

            #[2-2]: Target Access
            target = md_symbol['info_server']
            for key in updateID[:-1]:
                target = target[key]

            #[2-3]: Data Update
            target[updateID[-1]] = updateValue

            #[2-4]: Announcement
            prdEdit_prdAddress = baseAddress_prd + updateID
            far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': baseAddress_far+updateID},]}
            for procName in md_symbol['_subscribers']:
                func_sendPRDEDIT(targetProcess = procName, 
                                 prdAddress    = prdEdit_prdAddress, 
                                 prdContent    = updateValue)
                func_sendFAR(targetProcess  = procName, 
                             functionID     = 'onCurrenciesUpdate', 
                             functionParams = far_functionParams, 
                             farrHandler    = None)

    def __th_saveFirstOpenTS(self, task):
        #[1]: Instances
        tParams = task['params']
        symbol      = tParams['symbol']
        target      = tParams['target']
        firstOpenTS = tParams['firstOpenTS']
        md_symbol = self.__marketData[symbol]
        fReqs     = self.__fetchRequests
        pgConn    = self.__pgConn_write
        pgCursor  = self.__pgCursor_write
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Save the found firstOpenTS
        md_symbol[f'{target}_firstOpenTS'] = firstOpenTS
        try:
            pgQuery = f"UPDATE descriptors SET {target}_firstOpenTS = %s WHERE symbol = %s"
            params  = (md_symbol[f'{target}_firstOpenTS'], 
                       symbol)
            pgCursor.execute(pgQuery, params)
            pgConn.commit()
        except Exception as e:
            pgConn.rollback()
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Update First Open Timestamp On DB.\n"
                                     f" * Symbol:            {symbol}\n"
                                     f" * Target:            {target}\n"
                                     f" * New First Open TS: {firstOpenTS}\n"
                                     f" * Error:             {e}\n"
                                     f" * Detailed Trace:    {traceback.format_exc()}"
                                    ), 
                          logType = 'Error', 
                          color   = 'light_red')

        #[3]: Currency info update on PRD-GUI via PRD and notification by FAR
        prdEdit_prdAddress = ('CURRENCIES', symbol, f'{target}_firstOpenTS')
        far_functionParams = {'updatedContents': [{'symbol': symbol, 'id': (f'{target}_firstOpenTS',)}]}
        for processName in md_symbol['_subscribers']:
            func_sendPRDEDIT(targetProcess = processName, 
                             prdAddress    = prdEdit_prdAddress, 
                             prdContent    = md_symbol[f'{target}_firstOpenTS'])
            func_sendFAR(targetProcess  = processName, 
                         functionID     = 'onCurrenciesUpdate', 
                         functionParams = far_functionParams, 
                         farrHandler    = None)
        
        #[4]: Send Fetch Request If Possible
        stream_target = md_symbol[f'_stream_{target}s']
        if md_symbol['collecting'][1] and stream_target['firstOpenTS'] is not None:
            fReqs['pending'][target].add(symbol)

    """
    kline = ([0]:  openTS, 
             [1]:  closeTS, 
             [2]:  openPrice, 
             [3]:  highPrice, 
             [4]:  lowPrice, 
             [5]:  closePrice, 
             [6]:  nTrades, 
             [7]:  baseAssetVolume, 
             [8]:  quoteAssetVolume, 
             [9]:  baseAssetVolume_takerBuy, 
             [10]: quoteAssetVolume_takerBuy, 
             [11]: closed, 
             [12]: klineType
            )
    depth = ([0]: openTS, 
             [1]: closeTS,
             [2]:  bids5 (-4.0% ~ -5.0%)
             [3]:  bids4 (-3.0% ~ -4.0%)
             [4]:  bids3 (-2.0% ~ -3.0%)
             [5]:  bids2 (-1.0% ~ -2.0%)
             [6]:  bids1 (-0.2% ~ -1.0%)
             [7]:  bids0 ( 0.0% ~ -0.2%)
             [8]:  asks0 ( 0.0% ~  0.2%)
             [9]:  asks1 ( 0.2% ~  1.0%)
             [10]: asks2 ( 1.0% ~  2.0%)
             [11]: asks3 ( 2.0% ~  3.0%)
             [12]: asks4 ( 3.0% ~  4.0%)
             [13]: asks5 ( 4.0% ~  5.0%)
             [14]: closed,
             [15]: depthType
            )
    aggTrade = ([0]: openTS,
                [1]: closeTS, 
                [2]: quantity_buy,
                [3]: quantity_sell,
                [4]: nTrades_buy,
                [5]: nTrades_sell,
                [6]: notional_buy,
                [7]: notional_sell,
                [8]: closed,
                [9]: aggTradeType
               )
    metric = ([0]: openTS,
              [1]: closeTS, 
              [2]: open_interest,
              [3]: open_interest_value,
              [4]: long_short_ratio,
              [5]: closed,
              [6]: mType
               )
    """
    def __th_saveDataFetchResult(self, task):
        #[1]: Instances
        fReqs   = self.__fetchRequests
        tParams = task['params']
        requestID    = tParams['requestID']
        if tParams['status'] == 'failed':
            self.__handleDataFetchFailure(requestID, tParams.get('failure'))
            self.__updateFetchFlowControl()
            return
        target       = tParams['target']
        fetchedRange = tParams['fetchedRange']
        status       = tParams['status']
        data         = tParams['data']
        receivedRows = len(data or ())
        request = fReqs['active'][target].get(requestID, None)
        if request is None:
            with self.__fetchFlowLock:
                fReqs['queuedRows'] = max(0, fReqs['queuedRows']-receivedRows)
            self.__updateFetchFlowControl()
            return
        frType = request['type']
        md           = self.__marketData
        flowUpdated = False
        if target == 'metric' and 'recoverySerial' in request and data:
            summary = self.__summarizeMetricRecoveryRows(data)
            previous = request.setdefault('metricFields', {name: 0 for name in summary})
            for name, count in summary.items():
                previous[name] += count
        if target == 'metric' and 'recoverySerial' in request:
            request['processedRows'] = request.get('processedRows', 0)+receivedRows
            request['processedAt'] = time.time()
            if request['processedAt']-request.get('lastProcessedLog', 0) >= 60:
                request['lastProcessedLog'] = request['processedAt']
                recovery = fReqs.get('recovery', {}).get((request['symbol'], target), {'serial': request['recoverySerial']})
                self.__logMetricRecovery(request['symbol'], 'response_processed', recovery, request['fetchTargetRanges'],
                                         requestID, {'rows': request['processedRows'], 'status': status})

        #[2]: Result Interpretation
        if status in ('fetching', 'complete') and fetchedRange is not None:
            #[2-1]: Instances
            symbol    = request['symbol']
            md_symbol = md[symbol]
            aRanges   = md_symbol[f'{target}s_availableRanges']
            fRange    = fetchedRange
            if   frType == 'FILL':    fBuffer = md_symbol[f'_fetch_{target}s_fill']
            elif frType == 'REFETCH': fBuffer = md_symbol[f'_fetch_{target}s_refetch']
            dIdx_openTS  = COMMONDATAINDEXES['openTime'][target]
            dIdx_closeTS = COMMONDATAINDEXES['closeTime'][target]
            dIdx_source  = COMMONDATAINDEXES['source'][target]
            isMetric = target == 'metric'

            #[2-2]: Overlap Check
            if frType == 'FILL':
                aRanges_buffer = fBuffer['availableRanges']
                overlaps = []
                if aRanges        is not None and checkNewRangeOverlap(ranges = aRanges,        range_new = fRange): overlaps.append('DB')
                if aRanges_buffer is not None and checkNewRangeOverlap(ranges = aRanges_buffer, range_new = fRange): overlaps.append('BUFFER')
                if overlaps:
                    self.__logger(message = (f"A Data Ranges Overlap Detected While Attempting To Save Fetched Data. The Fetch Request Will Be Updated.\n"
                                            f" * Symbol:                    {symbol}\n"
                                            f" * Target:                    {target}\n"
                                            f" * Available Ranges - DB:     {aRanges}\n"
                                            f" * Available Ranges - BUFFER: {aRanges_buffer}\n"
                                            f" * Fetched Range:             {fRange}\n"
                                            f" * Overlaps:                  {overlaps}"
                                            ),
                                logType = 'Warning',
                                color   = 'light_red')
                    fReqs['pending'][target].add(symbol)
                    del fReqs['active'][target][requestID]
                    self.__updateFetchStatus()
                    with self.__fetchFlowLock:
                        fReqs['queuedRows'] = max(0, fReqs['queuedRows']-receivedRows)
                    self.__updateFetchFlowControl()
                    return
            
            #[2-3]: Dummy Control & Ranges Update
            #---[2-3-1]: FILL Case, Simply Find Dummy Ranges
            if frType == 'FILL':
                #[2-3-1-1]: Dummy Range
                fRanges_dummy = None
                nValidRows = len(data)
                for dl in data:
                    dl_source = dl[dIdx_source]
                    if dl_source in _FORMATTEDDATATYPE_NOSAVE and not (isMetric and dl_source == FORMATTEDDATATYPE_INCOMPLETE and
                                                                                     (dl[2] is not None or dl[3] is not None or dl[4] is not None)):
                        nValidRows -= 1
                        dl_openTS  = dl[dIdx_openTS]
                        dl_closeTS = dl[dIdx_closeTS]
                        if fRanges_dummy is None: fRanges_dummy = [[dl_openTS, dl_closeTS],]
                        else:
                            if fRanges_dummy[-1][1]+1 == dl_openTS: fRanges_dummy[-1][1] = dl_closeTS
                            else:                                   fRanges_dummy.append([dl_openTS, dl_closeTS])
                #[2-3-1-2]: Ranges Update
                fBuffer['availableRanges'] = mergeRangeToRanges(ranges = fBuffer['availableRanges'], range_new = fRange)
                fBuffer['dummyRanges']     = mergeRangesToRanges(ranges1 = fBuffer['dummyRanges'], ranges2 = fRanges_dummy)
            #---[2-3-2]: REFETCH Case, Filter Out Dummy Data
            elif frType == 'REFETCH':
                #[2-3-2-1]: Dummy Filtering
                import_aRanges = md_symbol[f'_fetch_{target}s_import']['availableRanges']
                data_filtered = []
                fRange_effective = []
                for dl in data:
                    dl_source = dl[dIdx_source]
                    if dl_source in _FORMATTEDDATATYPE_NOSAVE and not (isMetric and dl_source == FORMATTEDDATATYPE_INCOMPLETE and
                                                                                     (dl[2] is not None or dl[3] is not None or dl[4] is not None)):
                        continue
                    #[2-3-2-2]: Import Buffer Overlap Filtering
                    dl_tOpen  = dl[dIdx_openTS]
                    dl_tClose = dl[dIdx_closeTS]
                    if import_aRanges and any(r[0] <= dl_tOpen and dl_tClose <= r[1] for r in import_aRanges):
                        continue
                    data_filtered.append(dl)
                    #[2-3-2-3]: Effective Ranges Computation
                    if fRange_effective and fRange_effective[-1][1]+1 == dl_tOpen:
                        fRange_effective[-1][1] = dl_tClose
                    else:
                        fRange_effective.append([dl_tOpen, dl_tClose])
                data = data_filtered
                nValidRows = len(data)
                if data:
                    fBuffer['availableRanges'] = mergeRangesToRanges(ranges1 = fBuffer['availableRanges'], ranges2 = fRange_effective)

            #[2-5]: Buffer Update & Threshold Check
            if data:
                fBuffer['data'].extend(data)
                fReqs['validBufferLength'] += nValidRows
            with self.__fetchFlowLock:
                fReqs['queuedRows'] = max(0, fReqs['queuedRows']-receivedRows)
                fReqs['bufferedRows'] += len(data)
                self.__updateFetchFlowControl_locked()
            receivedRows = 0
            flowUpdated = True

            #[2-6]: Ranges Update & Announcement
            request['fetchedRanges'] = mergeRangeToRanges(ranges = request['fetchedRanges'], range_new = fRange)
                        
            #[2-7]: Fetch Status Update
            self.__updateFetchStatus(lastFetched = (symbol, target, time.time()))

        #[3]: Request Update
        if status in ('complete', 'terminate'):
            if target == 'metric' and 'recoverySerial' in request:
                recovery = fReqs.get('recovery', {}).get((request['symbol'], target), {'serial': request['recoverySerial']})
                if request.get('metricFields') is not None:
                    recovery['metricFields'] = request['metricFields']
                self.__logMetricRecovery(request['symbol'], 'request_'+status, recovery,
                                         self.__uncoveredFetchRanges(request['symbol'], target, request['fetchTargetRanges']),
                                         requestID, request.get('metricFields'))
            #[3-1]: Remove 
            del fReqs['active'][target][requestID]
            #[3-2]: On-Termination Fetch Status Update
            if status == 'terminate':
                self.__updateFetchStatus(lastFetched = None)
        if receivedRows:
            with self.__fetchFlowLock:
                fReqs['queuedRows'] = max(0, fReqs['queuedRows']-receivedRows)
        if not flowUpdated:
            self.__updateFetchFlowControl()

    def __th_onDataStreamReceival(self, task):
        #[1]: Stream & Closed Check
        tParams = task['params']
        symbol       = tParams['symbol']
        streamType   = tParams['streamType']
        streamedData = tParams['streamedData']
        if not streamedData[COMMONDATAINDEXES['closed'][streamType]]: return

        #[2]: Instances
        md_symbol = self.__marketData.get(symbol, None)
        if md_symbol is None: return
        fReqs        = self.__fetchRequests
        func_sendFAR = self.__ipcA.sendFAR
        sData = md_symbol[f'_stream_{streamType}s']
        sData_data        = sData[f'{streamType}s']
        sData_range       = sData['ranges']
        sData_firstOpenTS = sData['firstOpenTS']
        sData_lastOpenTS  = sData['lastOpenTS']

        #[3]: Collection Check
        if not md_symbol['collecting'][0]: 
            return

        #[4]: Range Check
        sd_openTS  = streamedData[COMMONDATAINDEXES['openTime'][streamType]]
        sd_closeTS = streamedData[COMMONDATAINDEXES['closeTime'][streamType]]
        source = streamedData[COMMONDATAINDEXES['source'][streamType]]
        if source in _FORMATTEDDATATYPE_NOSAVE or (streamType == 'metric' and any(value is None for value in streamedData[2:5])):
            self.__scheduleMarketRecovery(symbol, streamType, [[sd_openTS, sd_closeTS]],
                                          metricRows=[streamedData] if streamType == 'metric' else None)
        if sData_lastOpenTS is not None:
            openTS_expected = auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL,
                                                                       timestamp  = sData_lastOpenTS,
                                                                       mrktReg    = None,
                                                                       nTicks     = 1)
            #[4-1]: Forward Gap
            if openTS_expected < sd_openTS:
                gap_beg = openTS_expected
                gap_end = sd_openTS-1
                self.__scheduleMarketRecovery(symbol, streamType, [[gap_beg, gap_end]], immediate=streamType == 'metric')
                if streamType != 'metric' and not any(request['symbol'] == symbol for request in fReqs['active'][streamType].values()):
                    dispatchRID = func_sendFAR(targetProcess  = 'BINANCEAPI',
                                               functionID     = 'fetchData',
                                               functionParams = {'symbol':            symbol,
                                                                 'target':            streamType,
                                                                 'fetchTargetRanges': [(gap_beg, gap_end)]},
                                               farrHandler    = self.__farr_getDataFetchRequestResult)
                    if dispatchRID is not None:
                        fReqs['active'][streamType][dispatchRID] = {'symbol': symbol, 'type': 'FILL',
                                                                    'fetchedRanges': [], 'fetchTargetRanges': [(gap_beg, gap_end)]}
                    else:
                        self.__logger(message = f'Stream Gap Fetch Dispatch Failed: symbol={symbol}, target={streamType}; retry scheduled',
                                      logType = 'Warning', color = 'light_yellow')
                self.__logger(message = (f"Gap Detected In Stream Data.\n"
                                         f" * Symbol:      {symbol}\n"
                                         f" * Stream Type: {streamType}\n"
                                         f" * Gap Range:   [{gap_beg}, {gap_end}]"),
                              logType = 'Warning',
                              color   = 'light_yellow')

            #[4-2]: Reverse
            elif sd_openTS < openTS_expected:
                if (streamType == 'metric' and any(value is not None for value in streamedData[2:5]) and
                        self.__isSavableMarketRow(streamType, streamedData)):
                    # Poll responses can arrive after a newer minute. Preserve
                    # their fields through the normal conflict-safe writer,
                    # without moving the stream's forward timestamp backwards.
                    sData_data.append(streamedData)
                    sData['ranges'] = self.__mergeStorageRanges(sData_range, [[sd_openTS, sd_closeTS]])
                    self.__logger(message = f'Late Metric Stream Data Buffered For Storage: symbol={symbol}, openTS={sd_openTS}',
                                  logType = 'Diagnostic', color = 'light_cyan')
                    return
                self.__logger(message = (f"An Unexpected Streamed Data Detected And Will Be Disposed.\n"
                                         f" * Symbol:             {symbol}\n"
                                         f" * Streamed Data:      {streamedData}\n"
                                         f" * Received Timestamp: {streamedData[COMMONDATAINDEXES['openTime'][streamType]]}\n"
                                         f" * Expected Timestamp: {openTS_expected}"),
                              logType = 'Warning',
                              color   = 'light_yellow')
                return

        #[5]: First Stream Open TS Update & Fetch Request Pending Queue Append (If Collecting Historical And The First Open TS Is Found)
        if sData_firstOpenTS is None:
            if streamType == 'aggTrade':
                self.__scheduleAggTradeRestartRecovery(symbol, sd_openTS)
            elif streamType == 'metric':
                self.__scheduleMetricRecentRecovery(symbol, sd_openTS)
            sData['firstOpenTS'] = streamedData[COMMONDATAINDEXES['openTime'][streamType]]
            if md_symbol['collecting'][1] and md_symbol[f'{streamType}_firstOpenTS'] is not None: 
                fReqs['pending'][streamType].add(symbol)

        #[6]: Save The Streamed Data & Update Streamed Range
        sData_data.append(streamedData)
        if sData_range and sData_range[-1][1]+1 == sd_openTS: sData['ranges'][-1][1] = sd_closeTS
        else:                                                 sData['ranges'].append([sd_openTS, sd_closeTS])
        sData['lastOpenTS'] = sd_openTS

    def __th_compressDB(self, task):
        #[1]: Instances
        db_path       = self.__dmConfig['pg_directory']
        pgConn   = self.__pgConn_write
        pgCursor = self.__pgCursor_write
        func_logger   = self.__logger
        func_sendFARR = self.__ipcA.sendFARR

        #[2]: Compression
        compressionStarted = time.perf_counter()
        compressed        = True
        nCompressed_total = 0
        try:
            pgConn.rollback()
            pgConn.autocommit = True
            for table in ('klines', 'depths', 'aggtrades', 'metrics'):
                func_logger(message = f"Starting Compression For Table '{table}'", 
                            logType = 'Update', 
                            color   = 'light_cyan')
                chunks = self.__getCompressibleStorageChunks(pgCursor, table=table)
                nCompressed = 0
                if chunks:
                    pgCursor.execute('SELECT compress_chunk(c_name::regclass, if_not_compressed => true) FROM unnest(%s::text[]) AS c_name', (chunks,))
                    nCompressed = len(pgCursor.fetchall())
                nCompressed_total += nCompressed
                func_logger(message = f"Successfully Compressed {nCompressed} Chunks In Table '{table}'.", 
                            logType = 'Update', 
                            color   = 'light_green')
        except Exception as e:
            reader._storageError(e, 'compress')
            compressed = False
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Compress Market DB.\n"
                                   f" * Error:          {e}\n"
                                   f" * Detailed Trace: {traceback.format_exc()}"), 
                        logType = 'Error', 
                        color   = 'light_red')
        finally:
            reader._diagnostic('market_db_compression_ms', (time.perf_counter()-compressionStarted)*1000, stage = 'compress')
            reader._diagnostic('market_db_compressed_chunks', nCompressed_total, stage = 'compress')
            if compressed:
                reader._incident('market_db_failure', recovered = True, stage = 'compress')
            pgConn.rollback()
            pgConn.autocommit = False
            func_logger(message = "Market DB Compression Completed!", 
                        logType = 'Update', 
                        color   = 'light_green')

        #[3]: DB Status
        dbStatus = {'location':                db_path,
                    'driveSize_total':         None,
                    'driveSize_used':          None,
                    'driveSize_free':          None,
                    'size_total':              None,
                    'size_beforeCompression':  None,
                    'size_afterCompression':   None}
        try:
            dbStatus.update(self.__getDBStatus(pgCursor = pgCursor))
        except Exception as e:
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Read PostgreSQL Size After Compression.\n"
                                     f" * DB Path:        {db_path}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"), 
                        logType = 'Error', 
                        color   = 'light_red')
        finally:
            pgConn.rollback()

        #[4]: Result Return
        if compressed: message = f"Successfully Completed Market DB Compression! ({nCompressed_total} Chunks Compressed)"
        else:          message = f"Market DB Compression Failed."
        func_sendFARR(targetProcess  = task['requester'], 
                      functionResult = {'result':   compressed,
                                        'dbStatus': dbStatus,
                                        'message':  message}, 
                      requestID      = task['requestID'],
                      complete       = True)
    
    def __th_resetMarketData(self, task):
        #[1]: Instances
        tParams = task['params']
        symbols = tParams['symbols']
        cSymbols      = self.__collectingSymbols
        md            = self.__marketData
        fReqs         = self.__fetchRequests
        fReqs_pending = fReqs['pending']
        fReqs_active  = fReqs['active']
        pgConn        = self.__pgConn_write
        pgCursor      = self.__pgCursor_write
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR
        func_sendFARR    = self.__ipcA.sendFARR

        unknown = [symbol for symbol in symbols if symbol not in md]
        if unknown:
            func_sendFARR(targetProcess = task['requester'], requestID = task['requestID'], complete = True,
                          functionResult = {'result': False, 'message': f"Unregistered Symbols: {', '.join(unknown)}"})
            return
        symbols = list(dict.fromkeys(symbols))
        removedRows = 0
        removedValidRows = 0

        #[2]: DB Update
        try:
            pgParams = (symbols,)
            #[2-1]: Descriptor Update
            pgCursor.execute("""UPDATE descriptors 
                                SET kline_firstopents         = NULL,
                                    depth_firstopents         = NULL,
                                    aggTrade_firstopents      = NULL,
                                    metric_firstopents        = NULL,
                                    klines_availableranges    = NULL,
                                    klines_dummyranges        = NULL,
                                    depths_availableranges    = NULL,    
                                    depths_dummyranges        = NULL,
                                    aggtrades_availableranges = NULL, 
                                    aggtrades_dummyranges     = NULL,
                                    metrics_availableranges   = NULL, 
                                    metrics_dummyranges       = NULL
                                WHERE symbol = ANY(%s);
                            """, 
                            pgParams)
            #[2-2]: Historical Data Update
            pgCursor.execute("DELETE FROM klines    WHERE symbol = ANY(%s);", pgParams)
            pgCursor.execute("DELETE FROM depths    WHERE symbol = ANY(%s);", pgParams)
            pgCursor.execute("DELETE FROM aggTrades WHERE symbol = ANY(%s);", pgParams)
            pgCursor.execute("DELETE FROM metrics   WHERE symbol = ANY(%s);", pgParams)
            pgConn.commit()
        except Exception as e:
            pgConn.rollback()
            func_sendFARR(targetProcess  = task['requester'], 
                          functionResult = {'result':  False, 
                                            'message': f"An Unexpected Error Occurred While Attempting To Clear Market Data ({str(e)})."}, 
                          requestID      = task['requestID'],
                          complete       = True)
            return

        #[3]: Local Instances Update & PRD Edit
        for symbol in symbols:
            #[3-1]: Instances
            md_symbol = md.get(symbol, None)
            if md_symbol is None:
                continue
            far_updatedContents = []
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                for kind in ('fill', 'refetch', 'import'):
                    rows = md_symbol[f'_fetch_{target}s_{kind}']['data']
                    removedRows += len(rows)
                    removedValidRows += sum(1 for row in rows if self.__isSavableMarketRow(target, row))
            
            #[3-2]: Descriptor Reset
            md_symbol['kline_firstOpenTS']         = None
            md_symbol['depth_firstOpenTS']         = None
            md_symbol['aggTrade_firstOpenTS']      = None
            md_symbol['metric_firstOpenTS']        = None
            md_symbol['klines_availableRanges']    = None
            md_symbol['depths_availableRanges']    = None
            md_symbol['aggTrades_availableRanges'] = None
            md_symbol['metrics_availableRanges']   = None
            md_symbol['klines_dummyRanges']        = None
            md_symbol['depths_dummyRanges']        = None
            md_symbol['aggTrades_dummyRanges']     = None
            md_symbol['metrics_dummyRanges']       = None
            md_symbol['collecting']                = (False, False)
            md_symbol['_stream_klines']    = {'klines':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None}
            md_symbol['_stream_depths']    = {'depths':    list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None}
            md_symbol['_stream_aggTrades'] = {'aggTrades': list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None}
            md_symbol['_stream_metrics']   = {'metrics':   list(), 'ranges': list(), 'firstOpenTS': None, 'lastOpenTS': None}
            for fType in ('fill', 'refetch', 'import'):
                md_symbol[f'_fetch_klines_{fType}']['data'].clear()
                md_symbol[f'_fetch_klines_{fType}']['availableRanges'] = None
                md_symbol[f'_fetch_depths_{fType}']['data'].clear()
                md_symbol[f'_fetch_depths_{fType}']['availableRanges'] = None
                md_symbol[f'_fetch_aggTrades_{fType}']['data'].clear()
                md_symbol[f'_fetch_aggTrades_{fType}']['availableRanges'] = None
                md_symbol[f'_fetch_metrics_{fType}']['data'].clear()
                md_symbol[f'_fetch_metrics_{fType}']['availableRanges'] = None
                if fType == 'fill':
                    md_symbol[f'_fetch_klines_{fType}']['dummyRanges']    = None
                    md_symbol[f'_fetch_depths_{fType}']['dummyRanges']    = None
                    md_symbol[f'_fetch_aggTrades_{fType}']['dummyRanges'] = None
                    md_symbol[f'_fetch_metrics_{fType}']['dummyRanges']   = None
            
            #[3-3]: PRD Edit & FAR Announcement Params Collection
            for iKey in ('kline_firstOpenTS',
                         'depth_firstOpenTS',
                         'aggTrade_firstOpenTS',
                         'metric_firstOpenTS',
                         'klines_availableRanges',
                         'depths_availableRanges',
                         'aggTrades_availableRanges',
                         'metrics_availableRanges',
                         'klines_dummyRanges',
                         'depths_dummyRanges',
                         'aggTrades_dummyRanges',
                         'metrics_dummyRanges',
                         'collecting',
                         ):
                prdEdit_prdAddress = ('CURRENCIES', symbol, iKey)
                for procName in md_symbol['_subscribers']:
                    func_sendPRDEDIT(targetProcess = procName, 
                                     prdAddress    = prdEdit_prdAddress, 
                                     prdContent    = md_symbol[iKey])
                far_updatedContents.append({'symbol': symbol, 'id': (iKey,)})

            #[3-4]: FAR Announcement
            far_functionParams = {'updatedContents': far_updatedContents}
            for procName in md_symbol['_subscribers']:
                func_sendFAR(targetProcess  = procName, 
                             functionID     = 'onCurrenciesUpdate',
                             functionParams = far_functionParams, 
                             farrHandler    = None)

        #[4]: Symbol Collection Configuration Update & Announcement
        for symbol in symbols:
            cSymbols[symbol] = {'collectingStream':     False,
                                'collectingHistorical': False}
        self.__saveCollectingSymbolsList()
        updates_ba = [(symbol, False, False) for symbol in symbols]
        func_sendFAR(targetProcess  = 'BINANCEAPI', 
                     functionID     = 'onSymbolCollectionUpdate',
                     functionParams = {'updates': updates_ba}, 
                     farrHandler    = None)

        #[5]: Fetch Requests Clearing & Status Update
        #---[5-1]: Target Symbols Fetch Requests Clearing
        symbols_set = set(symbols)
        self.__cancelMarketRecovery(symbols_set)
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            for rID in [rID for rID, request in fReqs_active[target].items() if request['symbol'] in symbols_set]:
                del fReqs_active[target][rID]
            fReqs_pending[target] -= symbols_set
        #---[5-2]: Remove Only Discarded Buffer Rows; Queued Replies Still Drain Normally
        with self.__fetchFlowLock:
            fReqs['validBufferLength'] = max(0, fReqs['validBufferLength']-removedValidRows)
            fReqs['bufferedRows'] = max(0, fReqs['bufferedRows']-removedRows)
        #---[5-3]: Recompute Pressure Including Replies Still In The Queue
        self.__updateFetchFlowControl()
        #---[5-4]: Fetch Status Update
        self.__updateFetchStatus()

        #[6]: Send First Open Timestamps Search Requests
        for symbol in symbols:
            md_symbol = md.get(symbol, None)
            if md_symbol is None:
                continue
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                func_sendFAR(targetProcess  = 'BINANCEAPI', 
                             functionID     = 'getFirstOpenTS', 
                             functionParams = {'symbol': symbol, 
                                               'target': target},
                             farrHandler    = self.__farr_getFirstOpenTS)

        #[7]: Result Return
        func_sendFARR(targetProcess  = task['requester'], 
                      functionResult = {'result':  True, 
                                        'message': f"Market Data Successfully Cleared!"}, 
                      requestID      = task['requestID'],
                      complete       = True)

    def __th_refetchDummyMarketData(self, task):
        #[1]: Instances
        md      = self.__marketData
        fReqs   = self.__fetchRequests
        tParams = task['params']
        symbols = tParams['symbols']
        func_sendFAR  = self.__ipcA.sendFAR
        func_sendFARR = self.__ipcA.sendFARR

        unknown = [symbol for symbol in symbols if symbol not in md]
        if unknown or getattr(self, '_Worker__shuttingDown', False):
            message = f"Unregistered Symbols: {', '.join(unknown)}" if unknown else 'Market Is Shutting Down'
            func_sendFARR(targetProcess = task['requester'], requestID = task['requestID'], complete = True,
                          functionResult = {'result': False, 'message': message})
            return
        symbols = list(dict.fromkeys(symbols))

        #[2]: Dispatch Fetch Requests To BINANCEAPI
        fStatus_updated = False
        failedDispatches = []
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            #[2-1]: Instances
            fReqs_active  = fReqs['active'][target]

            #[2-2]: Dispatch Fetch Requests To BINANCEAPI
            for symbol in symbols:
                #[2-2-1]: Instances
                md_symbol = md[symbol]
                dRanges   = md_symbol[f'{target}s_dummyRanges']
                if not dRanges: continue
                self.__scheduleMarketRecovery(symbol, target, dRanges)
                if any(request['symbol'] == symbol for request in fReqs_active.values()):
                    continue

                #[2-2-2]: Determine Fetch Target Ranges
                ftRanges = [dRange.copy() for dRange in dRanges]

                #[2-2-3]: Dispatch Fetch Request
                dispatchRID = func_sendFAR(targetProcess  = 'BINANCEAPI', 
                                           functionID     = 'fetchData', 
                                           functionParams = {'symbol':            symbol,
                                                             'target':            target,
                                                             'fetchTargetRanges': ftRanges}, 
                                           farrHandler = self.__farr_getDataFetchRequestResult)
                if dispatchRID is not None:
                    fReqs_active[dispatchRID] = {'symbol': symbol, 'type': 'REFETCH',
                                                 'fetchedRanges': [], 'fetchTargetRanges': ftRanges}
                    fStatus_updated = True
                else:
                    failedDispatches.append((symbol, target))
                    self.__logger(message = f'Dummy Refetch Dispatch Failed: symbol={symbol}, target={target}; retry scheduled',
                                  logType = 'Warning', color = 'light_yellow')

        #[3]: Fetch Status Update Announcement
        if fStatus_updated:
            self.__updateFetchStatus()

        #[4]: Result Return
        func_sendFARR(targetProcess  = task['requester'], 
                      functionResult = {'result': not failedDispatches,
                                        'message': (f'Dummy Refetch Dispatch Failed For {failedDispatches}; retries scheduled for active historical collection'
                                                    if failedDispatches else 'Dummy Ranges Refetch Requests Successfully Requested!')},
                      requestID      = task['requestID'],
                      complete       = True)

    def __th_loadDummyMarketDataFromLocalNetwork(self, task):
        #[1]: Instances
        md      = self.__marketData
        tParams = task['params']
        symbols    = tParams['symbols']
        ipAddress  = tParams['ipAddress']
        portNumber = tParams['portNumber']
        dbName     = tParams['dbName']
        user       = tParams['user']
        password   = tParams['password']
        func_sendFAR  = self.__ipcA.sendFAR
        func_sendFARR = self.__ipcA.sendFARR
        func_logger   = self.__logger

        #[2]: Connection Attempt
        conn = None
        try:
            conn = psycopg2.connect(host     = ipAddress,
                                    port     = int(portNumber),
                                    dbname   = dbName,
                                    user     = user,
                                    password = password)
            cursor = conn.cursor()
        except Exception as e:
            func_sendFARR(targetProcess  = task['requester'], 
                          functionResult = {'result':  False, 
                                            'message': f"Connection Failed: ({str(e)})"}, 
                          requestID      = task['requestID'],
                          complete       = True)
            return
            
        #[3]: Get Descriptor Table Contents
        tSymbols  = set(symbols)
        md_remote = dict()
        try:
            cursor.execute("SELECT * FROM descriptors")
            descriptors = cursor.fetchall()
            for summaryRow in descriptors:
                symbol = summaryRow[0]
                if symbol not in tSymbols: continue
                kline_firstOpenTS         = summaryRow[4]
                depth_firstOpenTS         = summaryRow[5]
                aggTrade_firstOpenTS      = summaryRow[6]
                metric_firstOpenTS        = summaryRow[7]
                klines_availableRanges    = summaryRow[8]
                depths_availableRanges    = summaryRow[9]
                aggTrades_availableRanges = summaryRow[10]
                metrics_availableRanges   = summaryRow[11]
                klines_dummyRanges        = summaryRow[12]
                depths_dummyRanges        = summaryRow[13]
                aggTrades_dummyRanges     = summaryRow[14]
                metrics_dummyRanges       = summaryRow[15]
                md_remote[symbol] = {'kline_firstOpenTS':         kline_firstOpenTS,
                                     'depth_firstOpenTS':         depth_firstOpenTS,
                                     'aggTrade_firstOpenTS':      aggTrade_firstOpenTS,
                                     'metric_firstOpenTS':        metric_firstOpenTS,
                                     'klines_availableRanges':    klines_availableRanges,
                                     'depths_availableRanges':    depths_availableRanges,
                                     'aggTrades_availableRanges': aggTrades_availableRanges,
                                     'metrics_availableRanges':   metrics_availableRanges,
                                     'klines_dummyRanges':        klines_dummyRanges,
                                     'depths_dummyRanges':        depths_dummyRanges,
                                     'aggTrades_dummyRanges':     aggTrades_dummyRanges,
                                     'metrics_dummyRanges':       metrics_dummyRanges}
        except Exception as e:
            conn.rollback()
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Read The Remote Descriptor Table.\n"
                                   f" * Error:          {e}\n"
                                   f" * Detailed Trace: {traceback.format_exc()}"), 
                        logType = 'Error', 
                        color   = 'light_red')
            func_sendFARR(targetProcess  = task['requester'], 
                          functionResult = {'result':  False, 
                                            'message': f"Sync Error: {str(e)}"}, 
                          requestID      = task['requestID'],
                          complete       = True)
            return

        #[4]: Fetch Target Determination
        fetchTargets = {'kline':    dict(),
                        'depth':    dict(),
                        'aggTrade': dict(),
                        'metric':   dict()}
        for symbol in symbols:
            #[4-1]: Instances
            md_symbol        = md.get(symbol,        None)
            md_remote_symbol = md_remote.get(symbol, None)
            if md_symbol is None or md_remote_symbol is None:
                continue
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dRanges_local  = md_symbol[f'{target}s_dummyRanges']
                aRanges_remote = md_remote_symbol[f'{target}s_availableRanges']
                dRanges_remote = md_remote_symbol[f'{target}s_dummyRanges']
                if not dRanges_local:  continue
                if not aRanges_remote: continue

                #[4-2]: Intersections Between The Local Dummy Ranges And The Remote Available Ranges
                fRanges_initial = []
                for dRange_local in dRanges_local:
                    for aRange_remote in aRanges_remote:
                        overlap_beg = max(dRange_local[0], aRange_remote[0])
                        overlap_end = min(dRange_local[1], aRange_remote[1])
                        if overlap_beg <= overlap_end:
                            fRanges_initial.append([overlap_beg, overlap_end])
                if not fRanges_initial: continue

                #[4-3]: Remote Dummy Ranges Filtering
                if not dRanges_remote:
                    fRanges_final = fRanges_initial
                else:
                    fRanges_final = []
                    for fRange in fRanges_initial:
                        current_pieces = [fRange,]
                        for dRange_remote in dRanges_remote:
                            next_pieces = []
                            for piece in current_pieces:
                                overlap_beg = max(piece[0], dRange_remote[0])
                                overlap_end = min(piece[1], dRange_remote[1])
                                if overlap_beg <= overlap_end:
                                    if piece[0] < overlap_beg:
                                        next_pieces.append([piece[0], overlap_beg - 1])
                                    if overlap_end < piece[1]:
                                        next_pieces.append([overlap_end + 1, piece[1]])
                                else:
                                    next_pieces.append(piece)
                            current_pieces = next_pieces
                        fRanges_final.extend(current_pieces)
                if not fRanges_final: continue
                
                #[4-4]: Fragmented Ranges Merging
                fRanges_final.sort(key=lambda x: x[0])
                fRanges_merged = []
                for fRange in fRanges_final:
                    if not fRanges_merged or fRanges_merged[-1][1]+1 < fRange[0]:
                        fRanges_merged.append(fRange)
                    else:
                        fRanges_merged[-1][1] = fRange[1]

                #[4-5]: Save
                fetchTargets[target][symbol] = fRanges_merged

        #[5]: Data Fetch & Buffer Save
        nImported = 0
        for target, target_symbols in fetchTargets.items():
            dIdx_openTS  = COMMONDATAINDEXES['openTime'][target]
            dIdx_closeTS = COMMONDATAINDEXES['closeTime'][target]
            for symbol, ftrs in target_symbols.items():
                md_symbol    = md[symbol]
                fBuffer_import  = md_symbol[f'_fetch_{target}s_import']
                fBuffer_refetch = md_symbol[f'_fetch_{target}s_refetch']
                for ftr in ftrs:
                    fr_beg, fr_end = ftr
                    #[5-1]: Refetch Buffer Overlap Check
                    refetch_aRanges = fBuffer_refetch['availableRanges']
                    if refetch_aRanges:
                        ftr_ranges_effective = subtractRangesFromRanges(ranges1 = [[fr_beg, fr_end]],
                                                                        ranges2 = refetch_aRanges)
                    else:
                        ftr_ranges_effective = [[fr_beg, fr_end]]
                    if not ftr_ranges_effective:
                        continue

                    #[5-2]: Remote DB Fetch
                    try:
                        cursor.execute(PGQUERY_READFROMDB[target], (symbol, fr_beg, fr_end))
                        data_DB = cursor.fetchall()
                    except Exception as e:
                        self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Import Data From Local Network.\n"
                                                 f" * Error:          {e}\n"
                                                 f" * Detailed Trace: {traceback.format_exc()}"
                                                ),
                                      logType = 'Warning',
                                      color   = 'light_red')
                        continue
                    if not data_DB:
                        continue
                    if   target == 'kline':    fetchedData = [kl[:11]     +(True, kl[11])      for kl       in data_DB]
                    elif target == 'depth':    fetchedData = [depth[:14]  +(True, depth[14])   for depth    in data_DB]
                    elif target == 'aggTrade': fetchedData = [aggTrade[:8]+(True, aggTrade[8]) for aggTrade in data_DB]
                    elif target == 'metric':   fetchedData = [aggTrade[:5]+(True, aggTrade[5]) for aggTrade in data_DB]

                    #[5-3]: Filter Out Data That Falls Within Refetch Buffer Ranges
                    if refetch_aRanges:
                        fetchedData = [dl for dl in fetchedData
                                        if not any(r[0] <= dl[dIdx_openTS] and dl[dIdx_closeTS] <= r[1] for r in refetch_aRanges)]
                    if not fetchedData:
                        continue

                    #[5-4]: Effective Range Computation
                    fRange_effective = []
                    for dl in fetchedData:
                        dl_tOpen  = dl[dIdx_openTS]
                        dl_tClose = dl[dIdx_closeTS]
                        if fRange_effective and fRange_effective[-1][1]+1 == dl_tOpen:
                            fRange_effective[-1][1] = dl_tClose
                        else:
                            fRange_effective.append([dl_tOpen, dl_tClose])

                    #[5-5]: Buffer Update
                    fBuffer_import['data'].extend(fetchedData)
                    fBuffer_import['availableRanges'] = mergeRangesToRanges(ranges1 = fBuffer_import['availableRanges'],
                                                                                ranges2 = fRange_effective)
                    nImported += len(fetchedData)

        #[6]: Connection Close
        conn.close()

        #[7]: Result Return
        func_sendFARR(targetProcess  = task['requester'], 
                      functionResult = {'result':  True, 
                                        'message': f"Successfully Imported {nImported} Market Data!"}, 
                      requestID      = task['requestID'],
                      complete       = True)

    def __th_registerCurrencyInfoSubscription(self, task):
        #[1]: Instances
        requester = task['requester']
        tParams   = task['params']
        symbol = tParams['symbol']

        #[2]: Symbol Check
        md_symbol = self.__marketData.get(symbol, None)
        if md_symbol is None:
            return
        
        #[3]: Subscription Add
        md_symbol['_subscribers'].add(requester)

        #[4]: Symbol Market Data Announcement
        md_symbol_announce = {k: md_symbol[k] for k in _MARKETDATA_ANNOUNCEMENT_KEYS}
        self.__ipcA.sendPRDEDIT(targetProcess = requester, 
                                prdAddress    = ('CURRENCIES', symbol), 
                                prdContent    = md_symbol_announce)
        self.__ipcA.sendFAR(targetProcess  = requester, 
                            functionID     = 'onCurrenciesUpdate', 
                            functionParams = {'updatedContents': [{'symbol': symbol, 'id': '_ONFIRSTSUBSCRIPTION'},]}, 
                            farrHandler    = None)

    def __th_unregisterCurrencyInfoSubscription(self, task):
        #[1]: Instances
        requester = task['requester']
        tParams   = task['params']
        symbol = tParams['symbol']

        #[2]: Symbol Check
        md_symbol = self.__marketData.get(symbol, None)
        if md_symbol is None:
            return
        
        #[3]: Subscription Removal
        if requester in md_symbol['_subscribers']: 
            md_symbol['_subscribers'].remove(requester)
            self.__ipcA.sendPRDREMOVE(targetProcess = requester, 
                                      prdAddress    = ('CURRENCIES', symbol))

    def __th_cleanupAnalyzerSubscriptions(self, task):
        analyzerProcess = task['params']['analyzerProcess']
        for md_symbol in self.__marketData.values():
            md_symbol['_subscribers'].discard(analyzerProcess)
        self.__ipcA.sendFARR(targetProcess = task['requester'],
                             functionResult = {'result': True},
                             requestID = task['requestID'], complete = True)
    #Task Handlers END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #Thread Execution Handlers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __teh_readDBStatus(self, requester, requestID):
        #[1]: Instances
        pgPool        = self.__pgPool
        func_sendFARR = self.__ipcA.sendFARR
        db_path       = self.__dmConfig['pg_directory']
        dbStatus = {'location':                db_path,
                    'driveSize_total':         None,
                    'driveSize_used':          None,
                    'driveSize_free':          None,
                    'size_total':              None,
                    'size_beforeCompression':  None,
                    'size_afterCompression':   None}

        #[2]: Data Fetch
        pgConn = None
        #---[2-1]: Fetch Attempt
        try:
            #[2-1-1]: Connection & Cursor
            pgConn   = pgPool.getconn()
            pgCursor = pgConn.cursor()

            #[2-1-2]: DB Status
            dbStatus.update(self.__getDBStatus(pgCursor = pgCursor))

            #[2-1-3]: Close Transaction
            pgConn.rollback()

            #[2-1-4]: Return Return
            func_sendFARR(targetProcess  = requester, 
                          functionResult = {'type':     'market',
                                            'result':   True, 
                                            'dbStatus': dbStatus, 
                                            'message':  "DB Status Succesfully Read!"}, 
                          requestID      = requestID,
                          complete       = True)

        #---[2-2]: Exception Handling
        except Exception as e:
            #[2-2-1]: Return Return
            func_sendFARR(targetProcess  = requester, 
                          functionResult = {'type':     'market',
                                            'result':   False, 
                                            'dbStatus': dbStatus, 
                                            'message':  f"An Unexpected Error Occurred While Attempting To Read PostgreSQL Size. ({str(e)})"}, 
                          requestID      = requestID,
                          complete       = True)
            
            #[2-2-2]: Logging
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Read PostgreSQL Size.\n"
                                     f" * DB Path:        {db_path}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"), 
                          logType = 'Error', 
                          color   = 'light_red')
            
            #[2-2-3]: Rollback
            if pgConn is not None: pgConn.rollback()

        #---[2-3]: Connection Retrieval
        finally:
            if pgConn is not None: pgPool.putconn(pgConn)
        
    def fetchMarketData(self, symbol, target, fetchRange):
        return reader.fetchMarketData(self.__pgPool, self.__marketData, symbol, target, fetchRange)

    def __onFetchError(self, error):
        self.__logger(message = f'Market data query failed: {error}\n{traceback.format_exc()}', logType = 'Error', color = 'light_red')
    #Thread Execution Handlers END --------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #FAR & FARR Handlers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __far_registerCurrency(self, requester, symbol, info):
        #[1]: Requester Check
        if requester != 'BINANCEAPI':
            return
        self.__binanceFetchReady = True
        
        #[2]: Task Generation & Add
        task = {'type':      'registerCurrency',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol': symbol, 
                              'info':   info}
               }
        self.__taskQueue.put(task)
                
    def __far_onCurrencyInfoUpdate(self, requester, symbol, infoUpdates):
        #[1]: Requester Check
        if requester != 'BINANCEAPI':
            return
        self.__binanceFetchReady = True
        
        #[2]: Task Generation & Add
        task = {'type':      'onCurrencyInfoUpdate',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol':      symbol, 
                              'infoUpdates': infoUpdates}
               }
        self.__taskQueue.put(task)
    
    def __farr_getFirstOpenTS(self, responder, requestID, functionResult):
        #[1]: Function Result
        symbol      = functionResult['symbol']
        target      = functionResult['target']
        firstOpenTS = functionResult['firstOpenTS']
        if firstOpenTS is None:
            return

        #[2]: Task Generation & Add
        task = {'type':      'saveFirstOpenTS',
                'requester': None,
                'requestID': None,
                'params':    {'symbol':      symbol, 
                              'target':      target,
                              'firstOpenTS': firstOpenTS}
               }
        self.__taskQueue.put(task)

    def __farr_getDataFetchRequestResult(self, responder, requestID, functionResult):
        if responder != 'BINANCEAPI':
            return
        if (not isinstance(functionResult, dict) or
                not {'target', 'fetchedRange', 'status', 'data'} <= functionResult.keys() or
                functionResult['status'] not in ('fetching', 'complete', 'terminate')):
            self.__taskQueue_fetch.put_nowait({'type': 'saveDataFetchResult', 'requester': None, 'requestID': None,
                                              'params': {'requestID': requestID, 'status': 'failed', 'failure': functionResult}})
            return
        #[1]: Task Generation & Add
        task = {'type':      'saveDataFetchResult',
                'requester': None,
                'requestID': None,
                'params':    {'requestID':    requestID,
                              'target':       functionResult['target'],
                              'fetchedRange': functionResult['fetchedRange'], 
                              'status':       functionResult['status'],
                              'data':         functionResult['data']}
               }
        with self.__fetchFlowLock:
            self.__fetchRequests['queuedRows'] += len(functionResult['data'] or ())
            request = self.__fetchRequests['active'].get('metric', {}).get(requestID) if functionResult['target'] == 'metric' else None
            if request is not None and 'recoverySerial' in request:
                request['ipcReceivedAt'] = time.time()
                request['ipcRows'] = request.get('ipcRows', 0)+len(functionResult['data'] or ())
                if request['ipcReceivedAt']-request.get('lastIPCLog', 0) >= 60:
                    request['lastIPCLog'] = request['ipcReceivedAt']
                    self.__logMetricRecovery(request['symbol'], 'ipc_received', {'serial': request['recoverySerial']},
                        request['fetchTargetRanges'], requestID, {'rows': request['ipcRows'], 'status': functionResult['status']})
            self.__taskQueue_fetch.put_nowait(task)
            dispatchID = functionResult.get('dispatchID')
            if dispatchID is not None:
                self.__lastFetchDispatchID = max(self.__lastFetchDispatchID, dispatchID)
            self.__updateFetchFlowControl_locked(allowResume = False)
        if dispatchID is not None:
            self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI', functionID = 'acknowledgeMarketDataFetch',
                                functionParams = {'dispatchIDs': [dispatchID]}, farrHandler = None)
            
    def __far_onKlineStreamReceival(self, requester, symbol, kline):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        self.__binanceFetchReady = True
        
        #[2]: Task Generation & Add
        task = {'type':      'onDataStreamReceival',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol':       symbol, 
                              'streamType':   'kline',
                              'streamedData': kline}
               }
        self.__taskQueue_stream.put_nowait(task)

    def __far_onDepthStreamReceival(self, requester, symbol, depth):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        self.__binanceFetchReady = True
        
        #[2]: Task Generation & Add
        task = {'type':      'onDataStreamReceival',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol':       symbol, 
                              'streamType':   'depth',
                              'streamedData': depth}
               }
        self.__taskQueue_stream.put_nowait(task)

    def __far_onAggTradeStreamReceival(self, requester, symbol, aggTrade):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        self.__binanceFetchReady = True
        
        #[2]: Task Generation & Add
        task = {'type':      'onDataStreamReceival',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol':       symbol, 
                              'streamType':   'aggTrade',
                              'streamedData': aggTrade}
               }
        self.__taskQueue_stream.put_nowait(task)

    def __far_onMetricStreamReceival(self, requester, symbol, metric):
            #[1]: Source Check
            if requester != 'BINANCEAPI':
                return
            self.__binanceFetchReady = True
            
            #[2]: Task Generation & Add
            task = {'type':      'onDataStreamReceival',
                    'requester': requester,
                    'requestID': None,
                    'params':    {'symbol':       symbol, 
                                  'streamType':   'metric',
                                  'streamedData': metric}
                   }
            self.__taskQueue_stream.put_nowait(task)

    def __far_setMarketDataCollection(self, requester, requestID, symbols, mode):
        #[1]: Requester Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'result': None, 'message': f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
        
        #[2]: Task Generation & Add
        task = {'type':      'setMarketDataCollection',
                'requester': requester,
                'requestID': requestID,
                'params':    {'symbols': symbols,
                              'mode':    mode}
               }
        self.__taskQueue_priority.put(task)

    def __far_readDBStatus(self, requester, requestID):
        #[1]: Requester Check
        if requester != 'MAIN' and not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'type':     'market',
                                                   'result':   False, 
                                                   'dbStatus': None, 
                                                   'message':  f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
        
        #[2]: Task Submit
        self.__taskPool.submit(self.__teh_readDBStatus, requester, requestID)

    def __far_resetMarketData(self, requester, requestID, symbols):
        #[1]: Requester Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'result':  False,
                                                   'message': f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
            
        #[2]: Task Generation & Add
        task = {'type':      'resetMarketData',
                'requester': requester,
                'requestID': requestID,
                'params':    {'symbols': symbols}
               }
        self.__taskQueue_priority.put(task)

    def __far_refetchDummyMarketData(self, requester, requestID, symbols):
        #[1]: Requester Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'result':  False, 
                                                   'message': f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
            
        #[2]: Task Generation & Add
        task = {'type':      'refetchDummyMarketData',
                'requester': requester,
                'requestID': requestID,
                'params':    {'symbols': symbols}
               }
        self.__taskQueue_priority.put(task)

    def __far_compressMarketDB(self, requester, requestID):
        #[1]: Requester Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'result':  False, 
                                                   'message': f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
        
        #[2]: Task Generation & Add
        task = {'type':      'compressDB',
                'requester': requester,
                'requestID': requestID,
                'params':    None
               }
        self.__taskQueue_priority.put(task)

    def __far_loadDummyMarketDataFromLocalNetwork(self, requester, requestID, symbols, ipAddress, portNumber, dbName, user, password):
        #[1]: Requester Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'result':  False, 
                                                   'message': f"Invalid Requester"}, 
                                 requestID      = requestID,
                                 complete       = True)
            return
            
        #[2]: Task Generation & Add
        task = {'type':      'loadDummyMarketDataFromLocalNetwork',
                'requester': requester,
                'requestID': requestID,
                'params':    {'symbols': symbols,
                              'ipAddress':  ipAddress,
                              'portNumber': portNumber,
                              'dbName':     dbName,
                              'user':       user,
                              'password':   password}
               }
        self.__taskQueue_priority.put(task)

    def __far_registerCurrecnyInfoSubscription(self, requester, symbol):
        #[1]: Task Generation & Add
        task = {'type':      'registerCurrencyInfoSubscription',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol': symbol}
               }
        self.__taskQueue_priority.put(task)
    
    def __far_unregisterCurrecnyInfoSubscription(self, requester, symbol):
        #[1]: Task Generation & Add
        task = {'type':      'unregisterCurrencyInfoSubscription',
                'requester': requester,
                'requestID': None,
                'params':    {'symbol': symbol}
               }
        self.__taskQueue_priority.put(task)

    def __far_cleanupAnalyzerSubscriptions(self, requester, requestID, analyzerProcess):
        if requester != 'TRADEMANAGER' or not isinstance(analyzerProcess, str) or not analyzerProcess.startswith('ANALYZER') or not analyzerProcess[8:].isdigit():
            self.__ipcA.sendFARR(targetProcess = requester,
                                 functionResult = {'result': False, 'message': 'Invalid Analyzer cleanup request'},
                                 requestID = requestID, complete = True)
            return
        # Share the subscription task queue: ACK only after earlier registration
        # and removal tasks have finished, before a slot can be reused.
        self.__taskQueue_priority.put({'type': 'cleanupAnalyzerSubscriptions',
                                        'requester': requester, 'requestID': requestID,
                                        'params': {'analyzerProcess': analyzerProcess}})
    #FAR & FARR Handlers END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------




    
    #Auxilliary Functions -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __getDBStatus(self, pgCursor):
        db_path = self.__dmConfig['pg_directory']
        db_name = self.__pg_config['dbname']
        
        #[1]: DB Drive Size
        drive_usage = shutil.disk_usage(db_path)

        #[2]: Total DB Size
        pgCursor.execute(f"SELECT pg_database_size('{db_name}');")
        db_size_total = pgCursor.fetchone()[0]

        #[3]: Compression Size
        pgCursor.execute("""SELECT 
                            SUM(before_compression_total_bytes) AS before_bytes,
                            SUM(after_compression_total_bytes) AS after_bytes
                            FROM 
                            (
                            SELECT (hypertable_compression_stats(h.hypertable_name::regclass)).*
                            FROM timescaledb_information.hypertables h
                            ) AS stats_subquery;
                        """)
        comp_stats = pgCursor.fetchone()
        db_size_bc = int(comp_stats[0]) if comp_stats[0] is not None else None
        db_size_ac = int(comp_stats[1]) if comp_stats[1] is not None else None

        #[4]: Result Return
        dbStatus = {'location':                db_path,
                    'driveSize_total':         drive_usage.total,
                    'driveSize_used':          drive_usage.used,
                    'driveSize_free':          drive_usage.free,
                    'size_total':              db_size_total,
                    'size_beforeCompression':  db_size_bc,
                    'size_afterCompression':   db_size_ac}
        return dbStatus
    
    def __checkDBBusy(self):
        pgConn   = self.__pgConn_write
        pgCursor = self.__pgCursor_write
        self.__dbBusyCheckError = False
        try:
            pgCursor.execute("""SELECT EXISTS (SELECT 1
                                FROM pg_stat_activity
                                WHERE wait_event_type = 'IO');
                             """)
            io_waiting = pgCursor.fetchone()[0]
            reader._diagnostic('market_db_io_waiting', int(bool(io_waiting)), stage = 'write')
            reader._incident('market_db_failure', recovered = True, stage = 'connection')
            pgConn.rollback()
            return 0 < io_waiting and not getattr(self, '_Worker__finalStorageDrain', False)
        except Exception as e:
            reader._storageError(e, 'connection')
            self.__dbBusyCheckError = True
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Check DB IO Pending Activity. Possible Server Disconnection Or DB Corruption Suspected. User Attention Advised.\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"), 
                          logType = 'Error', 
                          color   = 'light_red')
            pgConn.rollback()
            return True

    def __updateFetchStatus(self, lastFetched = None, fetchSpeeds = None):
        #[1]: Instances
        fReqs   = self.__fetchRequests
        fStatus = self.__fetchStatus
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Parameters Update
        #---[2-1]: Last Fetched
        if lastFetched is not None:
            fStatus['lastFetched'] = lastFetched

        #---[2-2]: Remaining Ranges
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            rRangeWidth = 0
            for request in fReqs['active'][target].values():
                fetchedRanges_width     = sum(fr[1] -fr[0] +1 for fr  in request['fetchedRanges'])
                fetchTargetRanges_width = sum(ftr[1]-ftr[0]+1 for ftr in request['fetchTargetRanges'])
                rRangeWidth += (fetchTargetRanges_width-fetchedRanges_width)
            fStatus[f'remainingRanges_{target}'] = None if rRangeWidth == 0 else rRangeWidth

        #---[2-3]: Fetch Speed
        if fetchSpeeds is not None:
            for target, fSpeed in fetchSpeeds.items():
                if fSpeed is None:
                    continue
                fSpeed_prev = fStatus[f'fetchSpeed_{target}']
                if fSpeed_prev is None:
                    fSpeed = fSpeed
                else:
                    kValue = 2/(_FETCHSPEEDNSAMPLES+1)
                    fSpeed = (fSpeed*kValue) + (fSpeed_prev*(1-kValue))
                fStatus[f'fetchSpeed_{target}'] = fSpeed

        #---[2-4]: Estimated Completion Time
        fetchSpeed_sum = 0
        nContributors  = 0
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            fSpeed = fStatus[f'fetchSpeed_{target}']
            if fSpeed is not None:
                fetchSpeed_sum += fSpeed
                nContributors  += 1
        fetchSpeed_avg = None if nContributors == 0 else fetchSpeed_sum/nContributors
        if fetchSpeed_avg:
            etc_sum = 0
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                rRangeWidth = fStatus[f'remainingRanges_{target}']
                fSpeed      = fStatus[f'fetchSpeed_{target}']
                if rRangeWidth is None: continue
                if fSpeed is None:
                    etc_target = rRangeWidth/max(fetchSpeed_avg, 1e-12)
                else:
                    etc_target = rRangeWidth/max(fSpeed, 1e-12)
                etc_sum += etc_target
        else:
            etc_sum = None
        fStatus['estimatedTimeOfCompletion'] = etc_sum

        #[3]: Announcement
        func_sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'FETCHSTATUS', prdContent = self.__fetchStatus.copy())
        func_sendFAR(targetProcess  = 'GUI', 
                     functionID     = 'onFetchStatusUpdate', 
                     functionParams = None, 
                     farrHandler    = None)
    #Auxilliary Functions END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------


