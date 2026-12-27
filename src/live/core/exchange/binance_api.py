#ATM Modules
from common.comm import ipc
from common import diagnostics as diagnostics
import auxiliaries
import constants

#Python Modules
import time
import math
import socket
import binance
import termcolor
import os
import json
import traceback
import requests
import xml.etree.ElementTree as ET
import io
import zipfile
import polars
import csv
import hashlib
import re
import calendar
from decimal import Decimal
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from datetime import datetime, timezone, tzinfo, timedelta
from email.utils import parsedate_to_datetime
from collections import deque
from collections.abc import Mapping
from functools import lru_cache
from itertools import chain
from concurrent.futures import ThreadPoolExecutor
from threading import RLock

#External Constants
FORMATTEDDATATYPE_FETCHED    = constants.FORMATTEDDATATYPE_FETCHED
FORMATTEDDATATYPE_EMPTY      = constants.FORMATTEDDATATYPE_EMPTY
FORMATTEDDATATYPE_DUMMY      = constants.FORMATTEDDATATYPE_DUMMY
FORMATTEDDATATYPE_STREAMED   = constants.FORMATTEDDATATYPE_STREAMED
FORMATTEDDATATYPE_INCOMPLETE = constants.FORMATTEDDATATYPE_INCOMPLETE
KLINTERVAL                = constants.KLINTERVAL
KLINTERVAL_CLIENT         = constants.KLINTERVAL_CLIENT
KLINTERVAL_STREAM         = constants.KLINTERVAL_STREAM
KLINTERVAL_S              = constants.KLINTERVAL_S
KLINTERVAL_METRICS        = constants.KLINTERVAL_METRICS
KLINTERVAL_METRICS_CLIENT = constants.KLINTERVAL_METRICS_CLIENT
KLINTERVAL_METRICS_STREAM = constants.KLINTERVAL_METRICS_STREAM
KLINTERVAL_METRICS_S      = constants.KLINTERVAL_METRICS_S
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

DEPTHBINS                = constants.DEPTHBINS
DEPTHBINS_BID_THRESHOLDS = constants.DEPTHBINS_BID_THRESHOLDS
DEPTHBINS_ASK_THRESHOLDS = constants.DEPTHBINS_ASK_THRESHOLDS

_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

#Internal Constants
_METRIC_VALUE_LIMIT = float('inf')
_REST_COOLDOWN_LOCK = RLock()
_CONNECTIONSCHECKINTERVAL_NS = 1e9
_CONNECTIONSTATUS_BINANCE_DISCONNECTED = -1
_CONNECTIONSTATUS_BINANCE_CONNECTED    = 0
_CONNECTIONSTATUS_BINANCE_MAINTENANCE  = 1

_BINANCE_EXCHANGEINFOREADMAXATTEMPT        = 120
_BINANCE_EXCHANGEINFOREADATTEMPTINTERVAL_S = 0.5
_BINANCE_EXCHANGEINFOREADINTERVAL_S        = 60

_BINANCE_VISIONDATAUPDATEINTERVAL_NS                  = 3600e9
_BINANCE_FIRSTKLINEOPENTSSEARCHQUEUEUPDATEINTERVAL_NS = 1e9

_BINANCE_WEBSOCKETSTREAMCONNECTIONTRIES_MAX   = 3
_BINANCE_WEBSOCEKTSTREAMCONNECTIONINTERVAL_NS = 1e9

_BINANCE_ACCOUNTDATAREADINTERVAL_MIN_NS           = 1e9
_BINANCE_ACCOUNTDATAREADINTERVAL_MAX_NS           = 10e9
_BINANCE_ACCOUNTDATAREADTOLERATEDCONSECUTIVEFAILS = 3
_BINANCE_CREATEDORDERCHECKINTERVAL_NS      = 1e9
_BINANCE_CREATEDORDERCANCELLATIONTHRESHOLD = 600

_BINANCE_TWM_MAXQUEUESIZE                     = 50000
_BINANCE_TWM_CONNECTIONGENERATIONTIMEWINDOW_S = (15, 45)
_BINANCE_TWM_CONNECTIONGENERATIONINTERVAL_NS  = 1000e6
_BINANCE_TWM_EXPIRATIONCHECKINTERVAL_NS       = 100e6
_BINANCE_TWM_NSYMBOLSPERCONN                  = 50     #Recommended maximum number of streams per connection according to Binance WebSocket API is 200, in this program, it only utilizes 75% of that maximum recommended number (50 streams per conn, 3 streams per symbol -> 150 symbols per conn)
_BINANCE_TWM_STREAMRENEWALPERIOD_S            = 60*240 #Every 240 Minutes (4 Hours)
_BINANCE_TWM_CLOSEDKLINESMAXWAITTIME_S        = 15
_BINANCE_TWM_AGGTRADECLOSEGRACE_S             = 2

_BINANCE_TWM_STREAMDATATYPE_KLINE       = 'continuous_kline'
_BINANCE_TWM_STREAMDATATYPE_DEPTHUPDATE = 'depthUpdate'
_BINANCE_TWM_STREAMDATATYPE_AGGTRADES   = 'aggTrade'
_BINANCE_TWM_STREAMDATATYPE_METRIC      = 'metric'
_BINANCE_TWM_STREAMDATATYPE_FLAGS = {_BINANCE_TWM_STREAMDATATYPE_KLINE:       0b0001,
                                     _BINANCE_TWM_STREAMDATATYPE_DEPTHUPDATE: 0b0010,
                                     _BINANCE_TWM_STREAMDATATYPE_AGGTRADES:   0b0100,
                                     _BINANCE_TWM_STREAMDATATYPE_METRIC:      0b1000}
_BINANCE_TWM_ANNOUNCE_META = {'kline':    {'container': 'klines',    'paramKey': 'kline',    'fID': 'fID_kline',    'closedIdx': KLINDEX_CLOSED,     'flag': _BINANCE_TWM_STREAMDATATYPE_KLINE},
                              'depth':    {'container': 'depths',    'paramKey': 'depth',    'fID': 'fID_depth',    'closedIdx': DEPTHINDEX_CLOSED,  'flag': _BINANCE_TWM_STREAMDATATYPE_DEPTHUPDATE},
                              'aggTrade': {'container': 'aggTrades', 'paramKey': 'aggTrade', 'fID': 'fID_aggTrade', 'closedIdx': ATINDEX_CLOSED,     'flag': _BINANCE_TWM_STREAMDATATYPE_AGGTRADES},
                              'metric':   {'container': 'metrics',   'paramKey': 'metric',   'fID': 'fID_metric',   'closedIdx': METRICINDEX_CLOSED, 'flag': _BINANCE_TWM_STREAMDATATYPE_METRIC}}

_BINANCE_ACCEPTABLE_CONTRACT_TYPES     = {'PERPETUAL', 'TRADIFI_PERPETUAL'}
_BINANCE_RATELIMITTYPE_ORDERS          = 'ORDERS'
_BINANCE_RATELIMITTYPE_REQUESTWEIGHT   = 'REQUEST_WEIGHT'

_BINANCE_ORDERSTATUS_INTERPRETATION = {'NEW':              False,
                                       'PARTIALLY_FILLED': False,
                                       'FILLED':           True,
                                       'CANCELED':         True,
                                       'PENDING_CANCEL':   False,
                                       'REJECTED':         True,
                                       'EXPIRED':          True,
                                       'EXPIRED_IN_MATCH': True}

_BINANCE_FUTURESSTART_YEAR  = 2019
_BINANCE_FUTURESSTART_MONTH = 8
_BINANCE_FUTURESSTART_YEAR_TIMESTAMP  = 1546300800
_BINANCE_FUTURESSTART_MONTH_TIMESTAMP = 1564617600

_BINANCE_FETCHREQUESTIDS_STREAMPOLL = (('kline', 'stream'), ('depth', 'stream'), ('aggTrade', 'stream'), ('metric', 'stream'),
                                       ('kline', 'poll'),   ('depth', 'poll'),   ('aggTrade', 'poll'),   ('metric', 'poll'))
_BINANCE_FETCHREQUESTIDS_DM = (('kline', 'dm'), ('depth', 'dm'), ('aggTrade', 'dm'), ('metric', 'dm'))

TWMSTATUS_PREPARING = 0
TWMSTATUS_READY     = 1
TWMSTATUS_EXPIRED   = 2

SUBSCRIPTIONMODE_BIDSANDASKS = 0b01
SUBSCRIPTIONMODE_AGGTRADES   = 0b10


class _RESTCooldownError(RuntimeError):
    """A request was deferred locally; no request reached the exchange."""


def _diagnostic(name, value = 1, **tags):
    try:
        if diagnostics.enabled():
            diagnostics.observe(name, value, **tags)
    except Exception:
        pass


def _diagnosticsEnabled():
    try:
        return diagnostics.enabled()
    except Exception:
        return False


def _incident(name, recovered = False, **tags):
    try:
        if diagnostics.enabled():
            (diagnostics.recover if recovered else diagnostics.incident)(name, **tags)
    except Exception:
        pass


def _sampledStreamParams(params, subscription, symbol, opened, phase, stage, closed = True, recordDiagnostics = None):
    # Preserve the existing one-in-five-minute timing sample and payload shape.
    if not closed or opened % 300 != phase*60:
        return params
    try:
        enabled = _diagnosticsEnabled() if recordDiagnostics is None else recordDiagnostics
        if not (subscription.get('paperTiming', False)
                or enabled and subscription['subscriber'].startswith('ANALYZER')):
            return params
        # Receipt-side timing owns the trace. Preparing parameters is not delivery evidence.
        return dict(params, apiSent_ns = time.perf_counter_ns())
    except Exception:
        return params



class BinanceAPIManager:
    __interruptedDMFetchRequest       = None
    __dmPreemptionPreservedFutures    = 0
    __dmPreemptionSameDMResumes       = 0
    __dmPreemptionOtherDMFallbacks    = 0
    __diagnosticStreamMode           = False
    __diagnosticStreamCounts         = None

    def __streamDiagnosticCount(self, name, stage, amount = 1):
        if not self.__diagnosticStreamMode:
            return
        counts = self.__diagnosticStreamCounts
        if counts is None:
            counts = self.__diagnosticStreamCounts = {}
        key = (name, stage)
        counts[key] = counts.get(key, 0)+amount

    def __flushStreamDiagnostics(self, now_ns = None):
        counts = getattr(self, '_BinanceAPIManager__diagnosticStreamCounts', None)
        if counts:
            self.__diagnosticStreamCounts = {}
            try:
                if diagnostics.enabled():
                    grouped = {}
                    for (name, stage), value in counts.items():
                        grouped.setdefault(stage, []).append((name, value))
                    for stage, entries in grouped.items():
                        diagnostics.observe_many(tuple(name for name, _ in entries),
                                                 tuple(value for _, value in entries), stage = stage)
            except Exception:
                pass
        if now_ns is not None:
            self.__diagnosticStreamFlush_ns = now_ns+60000000000

    def __marketRESTBlocked(self, symbol = None):
        now = time.time()
        if now < getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0):
            return True
        cooldowns = getattr(self, '_BinanceAPIManager__invalidSymbolCooldowns', None)
        if symbol is None or not cooldowns or symbol not in cooldowns:
            return False
        with _REST_COOLDOWN_LOCK:
            if time.time_ns()/1e9 < cooldowns.get(symbol, 0):
                return True
            cooldowns.pop(symbol, None)
        _diagnostic('market_symbol_cooldown_expired', symbol = symbol)
        return False

    def __applyRESTError(self, error, symbol = None, blockMarket = True):
        response = getattr(error, 'response', None)
        headers = getattr(response, 'headers', None)
        headersKnown = (isinstance(headers, (dict, requests.structures.CaseInsensitiveDict))
                        and all(isinstance(header, str) for header in headers))
        status = getattr(error, 'status_code', getattr(response, 'status_code', None))
        self.__applyMetricRetryAfter(headers if headersKnown else {}, status)
        code = getattr(error, 'code', None)
        invalid = (symbol is not None and isinstance(error, binance.exceptions.BinanceAPIException)
                   and type(code) is int and code in (-1121, -1122))
        if invalid:
            with _REST_COOLDOWN_LOCK:
                cooldowns = getattr(self, '_BinanceAPIManager__invalidSymbolCooldowns', None)
                if cooldowns is None:
                    cooldowns = self.__invalidSymbolCooldowns = {}
                cooldowns[symbol] = max(cooldowns.get(symbol, 0), time.time_ns()/1e9+3600)
                pending = getattr(self, '_BinanceAPIManager__invalidSymbolDiagnosticPending', None)
                if pending is None:
                    pending = self.__invalidSymbolDiagnosticPending = set()
                pending.add(symbol)
            for request in getattr(self, '_BinanceAPIManager__binance_firstOpenTSSearchRequests', {}).get(symbol, {}).values():
                if request is not None and request.get('_status') == 'pending':
                    request['_waitUntil'] = max(request.get('_waitUntil', 0), cooldowns[symbol])
            _incident('market_invalid_symbol', symbol = symbol, code = code)
        localOnly = (invalid and type(status) is int and 400 <= status < 500
                     and status not in (418, 429) and headersKnown
                     and not any(header.lower() == 'retry-after' for header in headers))
        if not localOnly and (blockMarket or status in (418, 429) or self.__marketRESTBlocked()):
            self.__binance_fetchBlock = True
        return localOnly

    def __callREST(self, function, *, _stage, _market = False, **params):
        symbol = params.get('symbol')
        if self.__marketRESTBlocked(symbol if _market else None):
            _diagnostic('api_cooldown_deferred', stage = _stage)
            raise _RESTCooldownError('REST request deferred by server or symbol cooldown')
        started = time.perf_counter()
        _diagnostic('api_rest_operation_attempts', stage = _stage)
        try:
            result = function(**params)
        except Exception as error:
            self.__applyRESTError(error, symbol if _market else None, blockMarket = _market)
            code = getattr(error, 'code', None)
            _diagnostic('api_errors', stage = _stage, code = code if type(code) is int else type(error).__name__)
            with _REST_COOLDOWN_LOCK:
                failures = getattr(self, '_BinanceAPIManager__restDiagnosticFailures', None)
                if failures is None:
                    failures = self.__restDiagnosticFailures = set()
                failures.add(_stage)
            _incident('api_request_failure', stage = _stage, reason = type(error).__name__)
            raise
        else:
            response = (result if isinstance(getattr(result, 'headers', None), Mapping)
                        and type(getattr(result, 'status_code', None)) is int
                        else getattr(getattr(function, '__self__', None), 'response', None))
            headers = getattr(response, 'headers', None)
            status = getattr(response, 'status_code', None)
            failedResponse = type(status) is int and status >= 400
            if failedResponse:
                _diagnostic('api_errors', stage = _stage, code = status)
                with _REST_COOLDOWN_LOCK:
                    failures = getattr(self, '_BinanceAPIManager__restDiagnosticFailures', None)
                    if failures is None:
                        failures = self.__restDiagnosticFailures = set()
                    failures.add(_stage)
                _incident('api_request_failure', stage = _stage)
            else:
                failures = getattr(self, '_BinanceAPIManager__restDiagnosticFailures', None)
                if failures is not None and _stage in failures:
                    with _REST_COOLDOWN_LOCK:
                        failures.discard(_stage)
                    _incident('api_request_failure', recovered = True, stage = _stage)
            if _market and not failedResponse and symbol is not None:
                pending = getattr(self, '_BinanceAPIManager__invalidSymbolDiagnosticPending', None)
                if pending is not None and symbol in pending:
                    with _REST_COOLDOWN_LOCK:
                        pending.discard(symbol)
                    _incident('market_invalid_symbol', recovered = True, symbol = symbol)
            if isinstance(headers, Mapping):
                self.__applyMetricRetryAfter(headers, getattr(response, 'status_code', None))
                for header, metric in (('X-MBX-USED-WEIGHT-1M', 'api_server_weight'),
                                       ('X-MBX-ORDER-COUNT-1M', 'api_server_orders')):
                    try:
                        value = float(headers.get(header))
                        if math.isfinite(value) and value >= 0:
                            _diagnostic(metric, value, stage = _stage)
                    except (TypeError, ValueError, AttributeError):
                        pass
            return result
        finally:
            _diagnostic('api_latency_ms', (time.perf_counter()-started)*1000, stage = _stage)
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, ipcA):
        print(termcolor.colored("   Initializing", 'green'), termcolor.colored("BINANCEAPI Manager", 'light_blue'), termcolor.colored("----------------------------------------------------------------------------------------------------------------", 'green'))
        #IPC Assistance
        self.ipcA = ipcA
        #Project Path
        self.path_project = path_project
        #Process Configuration
        self.config_BinanceAPI = {'rateLimitIPSharingNumber': 1,
                                  'print_Update':             True,
                                  'print_Warning':            True,
                                  'print_Error':              True}
        self.__readBinanceAPIConfig()
        #Network & Binance Connection
        self.__connection_network_first   = True
        self.__connection_network         = False
        self.__connection_binance         = -1 #[-1]: Disconnected, [0]: Available, [1]: Maintenance
        self.__connection_serverAvailable = False
        self.__connection_binanceReadTimeoutDeferred = False
        self.__connection_lastConnectionsCheck_ns = 0
        #Binance
        self.__binance_client_default = None
        self.__binance_client_users   = dict()
        # Passive observers start only after the existing authentication checks.
        self.__accountShadowStreams = {}
        self.__accountShadowReports = {}
        self.__accountShadowSequence = 0
        self.__accountShadowNextBudget_ns = 0
        self.__binance_MarketExchangeInfo_Symbols     = dict()
        self.__binance_MarketExchangeInfo_Symbols_Set = set()
        self.__binance_MarketExchangeInfo_RateLimits  = None
        self.__binance_MarketExchangeInfo_LastRead_intervalN = -1
        #---Binance Vision Session
        self.__binance_visionSession  = requests.Session()
        self.__binance_visionExecutor = ThreadPoolExecutor(max_workers=20)
        bvs_retryStrategy = Retry(total            = 5, 
                                  backoff_factor   = 1, 
                                  status_forcelist = [500, 502, 503, 504], 
                                  allowed_methods  = ["GET"])
        bvs_adapter = HTTPAdapter(max_retries      = bvs_retryStrategy,
                                  pool_connections = 20,
                                  pool_maxsize     = 20)
        self.__binance_visionSession.mount("https://", bvs_adapter)
        self.__binance_visionSession.mount("http://",  bvs_adapter)

        #---TWM Connections & Interval Stream Generator
        self.__binance_TWM                                   = None
        self.__binance_TWM_StreamingTargets                  = set()
        self.__binance_TWM_StreamQueue                       = set()
        self.__binance_TWM_Connections                       = dict()
        self.__binance_TWM_StreamingData                     = dict()
        self.__binance_TWM_StreamingData_SubscriptionsBackUp = dict()
        self.__binance_TWM_LastConnectionGeneration_ns       = 0
        self.__binance_TWM_LastExpirationCheck_ns            = 0
        self.__binance_TWM_LastRenewal_intervalN             = 0
        self.__binance_TWM_Restart                           = None
        self.__binance_TWM_StreamHandlers = {_BINANCE_TWM_STREAMDATATYPE_KLINE:       self.__processTWMStreamMessages_Kline,
                                             _BINANCE_TWM_STREAMDATATYPE_DEPTHUPDATE: self.__processTWMStreamMessages_DepthUpdate,
                                             _BINANCE_TWM_STREAMDATATYPE_AGGTRADES:   self.__processTWMStreamMessages_AggTrade}
        self.__isg_last_check = None
        
        #---Fetch Control
        self.__binance_fetchBlock                            = False
        self.__binance_fetchRetryAfter                       = 0
        self.__binance_firstOpenTSSearchRequests             = dict()
        self.__binance_firstOpenTSSearchQueue                = dict()
        self.__binance_firstOpenTSSearchQueue_lastUpdated_ns = 0
        self.__binance_fetchRequests                         = dict()
        self.__binance_fetchRequests_ByStreamPoll            = set()
        self.__binance_fetchRequests_SymbolsByPriority       = {0: set(), 1: set(), 2: set()}
        self.__binance_fetchRequests_currentTarget           = None
        self.__currentFetchRequest                          = None
        self.__binance_fetchRequests_dmCausePause            = False
        self.__initializeFetchDispatchState()
        self.__binance_fetchTaskHandlers = {('REST',   'kline'):    self.__handleFetchTask_REST_kline,
                                            ('REST',   'depth'):    self.__handleFetchTask_REST_depth,
                                            ('REST',   'aggTrade'): self.__handleFetchTask_REST_aggTrade,
                                            ('REST',   'metric'):   self.__handleFetchTask_REST_metric,
                                            ('VISION', 'kline'):    self.__handleFetchTask_VISION_kline,
                                            ('VISION', 'depth'):    self.__handleFetchTask_VISION_depth,
                                            ('VISION', 'aggTrade'): self.__handleFetchTask_VISION_aggTrade,
                                            ('VISION', 'metric'):   self.__handleFetchTask_VISION_metric,}

        #---Account Data
        self.__binance_activatedAccounts_LocalIDs        = set()
        self.__binance_activatedAccounts_maxActivation   = 0
        self.__binance_activatedAccounts_readInterval_ns = _BINANCE_ACCOUNTDATAREADINTERVAL_MIN_NS
        self.__binance_activatedAccounts_lastDataRead_ns = 0
        self.__binance_activatedAccounts_dataReadRequest = False
        self.__binance_createdOrders                     = dict()

        #Initial Data Share
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CONFIGURATION', prdContent = self.config_BinanceAPI.copy())

        #FAR Registration
        #---GUI
        self.ipcA.addFARHandler('updateConfiguration', self.__far_updateConfiguration, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        #---DATAMANAGER
        self.ipcA.addFARHandler('onSymbolCollectionUpdate', self.__far_onSymbolCollectionUpdate,    executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('getFirstOpenTS',           self.__far_addFirstOpenTSSearchRequest, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('fetchData',                self.__far_addFetchRequestQueue,        executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('pauseMarketDataFetch',     self.__far_pauseMarketDataFetch,        executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('continueMarketDataFetch',  self.__far_continueMarketDataFetch,     executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('acknowledgeMarketDataFetch', self.__far_acknowledgeMarketDataFetch, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        #---TRADEMANAGER
        self.ipcA.addFARHandler('generateAccountInstance', self.__far_generateAccountInstance, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getAccountStreamDiagnostics', self.__far_getAccountStreamDiagnostics, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('removeAccountInstance',   self.__far_removeAccountInstance,   executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('cancelATMOpenOrders',      self.__far_cancelATMOpenOrders,      executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('setPositionMarginType',   self.__far_setPositionMarginType,   executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('setPositionLeverage',     self.__far_setPositionLeverage,     executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('createOrder',             self.__far_createOrder,             executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        self.ipcA.addFARHandler('cancelOrder',             self.__far_cancelOrder,             executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        #---#COMMON#
        self.ipcA.addFARHandler('registerStreamSubscription',   self.__far_registerStreamSubscription,   executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('unregisterStreamSubscription', self.__far_unregisterStreamSubscription, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('cleanupAnalyzerSubscriptions', self.__far_cleanupAnalyzerSubscriptions, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

        #Process Control
        self.__processLoopContinue = True

        print(termcolor.colored("   BINANCAPI Manager", 'light_blue'), termcolor.colored("Initialization Complete! -----------------------------------------------------------------------------------------------------", 'green'))
    #Manager Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    
    
    #Manager Process Functions ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def start(self):
        #Initial IPC Read
        self.__binance_TWM_StreamingTargets = self.ipcA.getPRD(processName = 'DATAMANAGER', prdAddress = 'STREAMINGSYMBOLS').copy()

        #Process Loop
        while self.__processLoopContinue:
            t_current_ns = time.perf_counter_ns()

            #Check network and server connection every certain interval
            if _CONNECTIONSCHECKINTERVAL_NS <= t_current_ns-self.__connection_lastConnectionsCheck_ns:
                self.__flushMemoryDiagnostics(time.time())
                self.__flushMetricRESTEvidence(time.time())
                self.__flushRecentRecoveryDiagnostics(time.time())
                self.__checkConnections()
                self.__connection_lastConnectionsCheck_ns = t_current_ns

            #If both network and binance connections are True
            if (self.__connection_network) and (self.__connection_binance == 0):
                #Check and update the API rate limit control variables
                self.__updateAPIRateLimiter()
                #Check market exchange info every certain interval
                self.__getMarketExchangeInfo()
                #Process WebSocket
                self.__processTWMStreamConnections()
                self.__generateInternalStreamMessages()
                self.__processTWMStreamMessages()
                #Data Fetching Process
                self.__updateFirstOpenTSSearchQueues()
                self.__processFirstOpenTSSearchRequests()
                self.__processFetchRequests()
                #Get data of any existing activated accounts
                self.__readActivatedAccountsData()
                if self.__accountShadowStreams:
                    self.__processAccountShadowStreams()
                #Check the completion of any created orders
                self.__checkCreatedOrdersCompletion()

            #Process any exsiting FAR and FARRs
            self.ipcA.processFARs()
            self.ipcA.processFARRs()

            #Loop Sleep
            if self.__loopSleepDeterminer(): time.sleep(0.001)

        self.__flushStreamDiagnostics()
        #Terminate TWM if it is alive
        try: 
            if self.__binance_TWM.is_alive(): self.__binance_TWM.stop()
            self.__binance_TWM.join()
        except: pass

    def __loopSleepDeterminer(self):
        if self.__connection_binanceReadTimeoutDeferred: return True
        #[1]: Instances
        conns = self.__binance_TWM_Connections

        #[2]: Stream Data Buffer Check
        if any(conn['buffer'] for conn in conns.values()): return False

        #[3]: Return True If No Hustle Is Needed
        return True

    def terminate(self, requester):
        self.__processLoopContinue = False
        self.__flushStreamDiagnostics()
        for localID in tuple(self.__accountShadowStreams):
            self.enableAccountShadow(localID, enabled=False)
        if self.__connection_binanceReadTimeoutDeferred:
            self.__onServerUnavailable()
    #Manager Process Functions END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Manager Internal Functions ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #---Manager Configuration
    def __readBinanceAPIConfig(self):
        #[1]: Configuration File Read
        try:
            config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'binanceAPIConfig.config')
            with open(config_dir, 'r') as f:
                config_loaded = json.load(f)
        except: 
            config_loaded = dict()

        #[2]: Contents Verification
        #---[2-1]: Rate Limit IP Sharing Number
        rateLimitIPSharingNumber = config_loaded.get('rateLimitIPSharingNumber', 1)
        if not isinstance(rateLimitIPSharingNumber, int): rateLimitIPSharingNumber = 1
        if not 1 <= rateLimitIPSharingNumber <= 5:        rateLimitIPSharingNumber = 1
        #---[2-2]: Print_Update
        print_update = config_loaded.get('print_Update', True)
        if not isinstance(print_update, bool): print_update = True
        #---[2-3]: Print_Warning
        print_warning = config_loaded.get('print_Warning', True)
        if not isinstance(print_warning, bool): print_warning = True
        #---[2-4]: Print_Error
        print_error = config_loaded.get('print_Error', True)
        if not isinstance(print_error, bool): print_error = True

        #[3]: Update and save the configuration
        self.config_BinanceAPI = {'rateLimitIPSharingNumber': int(rateLimitIPSharingNumber),
                                  'print_Update':             print_update,
                                  'print_Warning':            print_warning,
                                  'print_Error':              print_error}
        self.__saveBinanceAPIConfig()
    
    def __saveBinanceAPIConfig(self):
        #[1]: Reformat config for save
        config = self.config_BinanceAPI
        config_toSave = {'rateLimitIPSharingNumber': config['rateLimitIPSharingNumber'],
                         'print_Update':             config['print_Update'],
                         'print_Warning':            config['print_Warning'],
                         'print_Error':              config['print_Error']}

        #[2]: Save the reformatted configuration file
        config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'binanceAPIConfig.config')
        try:
            with open(config_dir, 'w') as f:
                json.dump(config_toSave, f, indent=4)
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting to Save Binance API Manager Configuration. User Attention Strongly Advised\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')





    #---Market Connection & Management
    def __checkConnections(self):
        #[1]: Get new connection status
        binancePreviousStatus = self.__connection_binance
        self.__connection_network = self.__checkNetworkConnection()
        if self.__connection_network and self.__connection_network_first: 
            self.__connection_network_first = False
            time.sleep(5)
        networkTimeoutFallback = (not self.__connection_network
                                  and self.__connection_network_exception == 'TimeoutError'
                                  and self.__connection_serverAvailable
                                  and not self.__connection_network_first
                                  and self.__connection_binance == _CONNECTIONSTATUS_BINANCE_CONNECTED
                                  and self.__binance_client_default is not None
                                  and not self.__binance_client_users
                                  and not self.__binance_activatedAccounts_LocalIDs
                                  and not self.__binance_createdOrders
                                  and not self.__binance_fetchBlock
                                  and time.time() >= self.__binance_fetchRetryAfter)
        if self.__connection_network or networkTimeoutFallback:
            self.__connection_binance = self.__checkBinanceConnection()
        else:
            self.__connection_binance = _CONNECTIONSTATUS_BINANCE_DISCONNECTED
        if networkTimeoutFallback:
            self.__connection_network = (self.__connection_binance_exception is None
                                         and type(self.__connection_binance) is int
                                         and self.__connection_binance == _CONNECTIONSTATUS_BINANCE_CONNECTED)
            try:
                now = time.time()
                if 60 <= now-getattr(self, '_BinanceAPIManager__connection_networkTimeoutDiagnostic_s', 0):
                    self.__connection_networkTimeoutDiagnostic_s = now
                    self.__logger(message = (f"Network Probe Timeout: unix_s={now} pid={os.getpid()} "
                                             f"network_exception=TimeoutError binance_checked=True "
                                             f"binance_status={self.__connection_binance if type(self.__connection_binance) is int else None} "
                                             f"binance_exception={self.__connection_binance_exception} "
                                             f"market_data_connection_preserved={self.__connection_network}"),
                                  logType = 'Diagnostic', color = 'light_yellow')
            except: pass
        serverAvailable = self.__connection_network and self.__connection_binance == _CONNECTIONSTATUS_BINANCE_CONNECTED
        if serverAvailable and self.__connection_serverAvailable:
            return

        #[2]: Connection status update handling
        wasDeferred = self.__connection_binanceReadTimeoutDeferred
        deferCandidate = (not wasDeferred
                            and self.__connection_serverAvailable
                            and self.__connection_network
                            and self.__connection_network_exception is None
                            and self.__connection_binance_exception == 'ReadTimeout'
                            and type(binancePreviousStatus) is int
                            and binancePreviousStatus == _CONNECTIONSTATUS_BINANCE_CONNECTED)
        preserveMarketConnection = ((wasDeferred or deferCandidate) and self.__canPreserveMarketConnection())
        deferUnavailable = deferCandidate and preserveMarketConnection
        unavailableEntering = ((self.__connection_serverAvailable and not serverAvailable and not deferUnavailable)
                               or (wasDeferred and (not serverAvailable or not preserveMarketConnection)))
        if wasDeferred and not preserveMarketConnection:
            self.__connection_binance = _CONNECTIONSTATUS_BINANCE_DISCONNECTED
            serverAvailable = False
        if self.__connection_serverAvailable != serverAvailable or unavailableEntering:
            try:
                binanceSkipped = not (self.__connection_network or networkTimeoutFallback)
                binanceException = None if binanceSkipped else self.__connection_binance_exception
                binanceStatus = self.__connection_binance if not binanceSkipped and binanceException is None and type(self.__connection_binance) is int else None
                self.__logger(message = (f"Connection State Transition: unix_s={time.time()} pid={os.getpid()} "
                                         f"available_before={self.__connection_serverAvailable} available_after={serverAvailable} "
                                         f"network={self.__connection_network} network_exception={self.__connection_network_exception} "
                                         f"binance_skipped={binanceSkipped} binance_status={binanceStatus} binance_exception={binanceException} "
                                         f"onServerUnavailable_entering={unavailableEntering} "
                                         f"market_cleanup_deferred={deferUnavailable} market_cleanup_was_deferred={wasDeferred}"),
                              logType = 'Diagnostic', color = 'light_yellow')
            except: pass
        if unavailableEntering: self.__onServerUnavailable()
        if deferUnavailable:
            self.__connection_binanceReadTimeoutDeferred = True
        elif wasDeferred:
            self.__connection_binanceReadTimeoutDeferred = False
        elif not self.__connection_serverAvailable and serverAvailable:
            self.__onServerAvailable()
        self.__connection_serverAvailable = serverAvailable

    def __canPreserveMarketConnection(self):
        if (self.__binance_client_default is None
                or self.__binance_client_users
                or self.__binance_activatedAccounts_LocalIDs
                or self.__binance_createdOrders
                or self.__binance_fetchBlock
                or time.time() < self.__binance_fetchRetryAfter
                or self.__binance_TWM is None):
            return False
        try:
            return (self.__binance_TWM.is_alive()
                    and any(conn['status'] == TWMSTATUS_READY
                            and conn['connectionName_market'] is not None
                            and conn['connectionName_public'] is not None
                            for conn in self.__binance_TWM_Connections.values()))
        except Exception:
            return False
    
    def __checkNetworkConnection(self):
        self.__connection_network_exception = None
        testSocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        testSocket.settimeout(1)
        try:
            testSocket.connect(("www.google.com", 80))
            testSocket.close()
            return True
        except BaseException as e:
            self.__connection_network_exception = type(e).__name__
            return False
    
    def __checkBinanceConnection(self):
        self.__connection_binance_exception = None
        if self.__marketRESTBlocked():
            # A server-directed pause is not evidence of a disconnected stream.
            return getattr(self, '_BinanceAPIManager__connection_binance', _CONNECTIONSTATUS_BINANCE_DISCONNECTED)
        try:
            if self.__binance_client_default is None:
                client = self.__callREST(binance.Client, _stage = 'client_setup')
                status = self.__callREST(client.get_system_status, _stage = 'get_system_status', )['status']
                self.__binance_client_default = client
                return status
            else: 
                return self.__callREST(self.__binance_client_default.get_system_status, _stage = 'get_system_status', )['status']
        except BaseException as e:
            self.__connection_binance_exception = type(e).__name__
            return _CONNECTIONSTATUS_BINANCE_DISCONNECTED
    
    def __onServerAvailable(self):
        self.__logger(message = "BINANCE SERVER NOW AVAILABLE!", logType = 'Update', color = 'light_green')
        #Market Exchange Info Read
        if self.__getMarketExchangeInfo(): self.__logger(message = "Binance Futures Exchange Information Read Successful", logType = 'Update', color = 'light_green')
        else:                              self.__logger(message = "Binance Futures Exchange Information Read Failed",     logType = 'Update', color = 'light_red')
        #Threaded WebSocket Manager
        if self.__binance_TWM is None:
            self.__binance_TWM = binance.ThreadedWebsocketManager(max_queue_size = _BINANCE_TWM_MAXQUEUESIZE)
            self.__binance_TWM.start()
            self.__logger(message = "Binance Threaded WebSocket Manager Generated and Started", logType = 'Update', color = 'light_green')
    
    def __onServerUnavailable(self):
        self.__connection_binanceReadTimeoutDeferred = False
        #[1]: Logging
        self.__logger(message = "BINANCE SERVER NOW UNAVAILABLE!", logType = 'Update', color = 'light_red')

        #[2]: Reset the default binance client and market info
        #---[1-1]: Clear the binance default client
        self.__binance_client_default = None
        #---[1-2]: Clear the read market exchange info
        self.__binance_MarketExchangeInfo_Symbols.clear()
        self.__binance_MarketExchangeInfo_Symbols_Set.clear()
        self.__binance_MarketExchangeInfo_RateLimits         = None
        self.__binance_MarketExchangeInfo_LastRead_intervalN = -1

        #[3]: WebSocket
        for conn in self.__binance_TWM_Connections.values():
            try:    self.__binance_TWM.stop_socket(conn['connectionName_market'])
            except: pass
            try:    self.__binance_TWM.stop_socket(conn['connectionName_public'])
            except: pass
        self.__binance_TWM_StreamQueue.clear()
        self.__binance_TWM_Connections.clear()
        for symbol, sd in self.__binance_TWM_StreamingData.items():
            self.__binance_TWM_StreamingData_SubscriptionsBackUp[symbol] = sd['subscriptions']
        self.__binance_TWM_StreamingData.clear()
        self.__binance_TWM_Restart = None
    
    def __updateAPIRateLimiter(self):
        for limitType in self.__binance_MarketExchangeInfo_RateLimits:
            for rateLimit in self.__binance_MarketExchangeInfo_RateLimits[limitType]:
                t_current_intervalN = int(time.time()/rateLimit['interval_sec'])
                if not (rateLimit['tracker_intervalN'] < t_current_intervalN): continue
                if (rateLimit['tracker_intervalN'] != -1):
                    rateLimit['tracker_usedLimit'] = 0
                    self.__binance_fetchBlock = time.time() < getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0)
                rateLimit['tracker_intervalN'] = t_current_intervalN
    
    def __getMarketExchangeInfo(self):
        #[1]: Processing Interval Check
        t_current_intervalN = int(time.time()/_BINANCE_EXCHANGEINFOREADINTERVAL_S)
        if not (self.__binance_MarketExchangeInfo_LastRead_intervalN < t_current_intervalN): 
            return False
        
        #[2]: Market Exchange Info Read Attempt
        exchangeInfo_futures = None
        nAttempts = 0
        while (nAttempts < _BINANCE_EXCHANGEINFOREADMAXATTEMPT):
            if self.__marketRESTBlocked():
                return False
            self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, apply = True)
            try:    
                exchangeInfo_futures = self.__callREST(self.__binance_client_default.futures_exchange_info, _stage = 'futures_exchange_info', )
                break
            except Exception:
                if self.__marketRESTBlocked():
                    return False
                nAttempts += 1
                _diagnostic('api_retries', stage = 'exchange_info')
                time.sleep(_BINANCE_EXCHANGEINFOREADATTEMPTINTERVAL_S)
        if exchangeInfo_futures is None: 
            return False

        #[3]: If rateLimits is not read, read it
        if self.__binance_MarketExchangeInfo_RateLimits is None:
            """
            <Example>
            exchangeInfo_futures['rateLimits'] = [{'rateLimitType': 'REQUEST_WEIGHT', 'interval': 'MINUTE', 'intervalNum': 1, 'limit': 2400}, 
                                                  {'rateLimitType': 'ORDERS', 'interval': 'MINUTE', 'intervalNum': 1, 'limit': 1200}, 
                                                  {'rateLimitType': 'ORDERS', 'interval': 'SECOND', 'intervalNum': 10, 'limit': 300}]
            """
            self.__binance_MarketExchangeInfo_RateLimits = dict()
            for rateLimit in exchangeInfo_futures['rateLimits']: 
                limitType = rateLimit['rateLimitType']
                if limitType not in self.__binance_MarketExchangeInfo_RateLimits: 
                    self.__binance_MarketExchangeInfo_RateLimits[limitType] = []
                if   rateLimit['interval'] == 'SECOND': interval_sec =    1*rateLimit['intervalNum']
                elif rateLimit['interval'] == 'MINUTE': interval_sec =   60*rateLimit['intervalNum']
                elif rateLimit['interval'] == 'HOUR':   interval_sec = 3600*rateLimit['intervalNum']
                else: 
                    interval_sec = None
                    self.__logger(message = f"An unexpected interval detected while attempting to read market exchange info - rateLimits. User attention advised!\n * {str(rateLimit)}", 
                                  logType = 'Warning', 
                                  color   = 'light_red')
                if interval_sec is not None: 
                    rl_this = {'interval_sec':      interval_sec, 
                               'limit':             rateLimit['limit'], 
                               'tracker_intervalN': int(time.time()/interval_sec), 
                               'tracker_usedLimit': rateLimit['limit']}
                    self.__binance_MarketExchangeInfo_RateLimits[limitType].append(rl_this)
            #Activated Accounts Data Read Limit Update
            self.__computeMaximumNumberOfAccountsActivation()
            self.__computeActivatedAccountsDataReadInterval()

        #[4]: Read Symbols Info
        #---[4-1]: Re-organize the currency information in terms of the symbols
        marketExchangeInfo_Symbols = dict()
        """
        <Example>
        exchangeInfo_futures['symbols'][0] = {'symbol': 'BTCUSDT', 
                                              'pair': 'BTCUSDT', 
                                              'contractType': 'PERPETUAL', 
                                              'deliveryDate': 4133404800000, 
                                              'onboardDate': 1569398400000, 
                                              'status': 'TRADING', 
                                              'maintMarginPercent': '2.5000', 
                                              'requiredMarginPercent': '5.0000', 
                                              'baseAsset': 'BTC', 
                                              'quoteAsset': 'USDT', 
                                              'marginAsset': 'USDT', 
                                              'pricePrecision': 2, 
                                              'quantityPrecision': 3, 
                                              'baseAssetPrecision': 8, 
                                              'quotePrecision': 8, 
                                              'underlyingType': 'COIN', 
                                              'underlyingSubType': ['PoW'], 
                                              'settlePlan': 0, 
                                              'triggerProtect': '0.0500', 
                                              'liquidationFee': '0.012500', 
                                              'marketTakeBound': '0.05', 
                                              'maxMoveOrderLimit': 10000, 
                                              'filters': [{'minPrice': '556.80', 'tickSize': '0.10', 'maxPrice': '4529764', 'filterType': 'PRICE_FILTER'}, 
                                                          {'minQty': '0.001', 'stepSize': '0.001', 'maxQty': '1000', 'filterType': 'LOT_SIZE'}, 
                                                          {'minQty': '0.001', 'maxQty': '120', 'filterType': 'MARKET_LOT_SIZE', 'stepSize': '0.001'}, 
                                                          {'limit': 200, 'filterType': 'MAX_NUM_ORDERS'}, 
                                                          {'limit': 10, 'filterType': 'MAX_NUM_ALGO_ORDERS'}, 
                                                          {'notional': '100', 'filterType': 'MIN_NOTIONAL'}, 
                                                          {'multiplierDecimal': '4', 'multiplierUp': '1.0500', 'multiplierDown': '0.9500', 'filterType': 'PERCENT_PRICE'}], 
                                              'orderTypes': ['LIMIT', 'MARKET', 'STOP', 'STOP_MARKET', 'TAKE_PROFIT', 'TAKE_PROFIT_MARKET', 'TRAILING_STOP_MARKET'], 
                                              'timeInForce': ['GTC', 'IOC', 'FOK', 'GTX', 'GTD']}
        """ #Expand to check a data example
        for cInfo in exchangeInfo_futures['symbols']:
            #[4-1-1]: Instances
            symbol       = cInfo['symbol']
            contractType = cInfo['contractType']

            #[4-1-2]: Contract Type Check
            if contractType not in _BINANCE_ACCEPTABLE_CONTRACT_TYPES: 
                continue

            #[4-1-3]: Exchange Info Recording
            marketExchangeInfo_Symbols[cInfo['symbol']] = cInfo

        #---[4-2]: Identify added and removed assets
        sd    = self.__binance_TWM_StreamingData
        sq    = self.__binance_TWM_StreamQueue
        st    = self.__binance_TWM_StreamingTargets
        fotsr = self.__binance_firstOpenTSSearchRequests
        fotsq = self.__binance_firstOpenTSSearchQueue
        symbols_new  = set(marketExchangeInfo_Symbols)
        symbols_prev = self.__binance_MarketExchangeInfo_Symbols_Set
        symbols_added   = symbols_new-symbols_prev
        symbols_removed = symbols_prev-symbols_new
        symbols_still   = symbols_prev-symbols_added-symbols_removed

        #------[4-2-1]: Handle Added Symbols
        for symbol in symbols_added:
            #[4-2-1-1]: Save symbol information & prepare local tracker
            marketExchangeInfo_thisSymbol = marketExchangeInfo_Symbols[symbol]
            self.__binance_MarketExchangeInfo_Symbols[symbol] = marketExchangeInfo_thisSymbol

            #[4-2-1-2]: If trading, add to the functional trackers
            if marketExchangeInfo_thisSymbol['status'] == 'TRADING':
                #[4-2-1-2-1]: Streaming Queue
                if symbol not in sd and symbol in st: 
                    sq.add(symbol)

            #[4-2-1-3]: Send FAR to the DataManager for the currency registration
            self.ipcA.sendFAR(targetProcess  = 'DATAMANAGER', 
                              functionID     = 'registerCurrency', 
                              functionParams = {'symbol': symbol, 
                                                'info':   marketExchangeInfo_thisSymbol}, 
                              farrHandler    = None)

        #------[4-2-2]: Handle Removed Symbols
        for symbol in symbols_removed:
            #[4-2-2-1]: Market Exchange Info Update
            del self.__binance_MarketExchangeInfo_Symbols[symbol]
            self.__binance_MarketExchangeInfo_Symbols_Set.remove(symbol)

            #[4-2-2-2]: Functional Trackers
            #---[4-2-2-2-1]: First Open TS Search Requests
            if symbol in fotsr:
                del fotsr[symbol]
                if symbol in fotsq: 
                    del fotsq[symbol]
            #---[4-2-2-2-2]: Stream Queue
            if symbol in sq:                
                sq.remove(symbol)
            
            #[4-2-2-3]: Status Update Announcement
            self.ipcA.sendFAR(targetProcess  = 'DATAMANAGER', 
                              functionID     = 'onCurrencyInfoUpdate', 
                              functionParams = {'symbol': symbol, 
                                                'infoUpdates': [{'id': ('status',), 'value': 'REMOVED'}]}, 
                              farrHandler    = None)

        #------[4-2-3]: Check for any changes to the currencies information and respond
        for symbol in symbols_still:
            #[4-2-3-1]: Instances
            currencyInfo_prev = self.__binance_MarketExchangeInfo_Symbols[symbol]
            currencyInfo_new  = marketExchangeInfo_Symbols[symbol]

            #[4-2-3-2]: Information Update
            updates = []
            #---[4-2-3-2-1]: Trading Status
            status_prev = currencyInfo_prev['status']
            status_new  = currencyInfo_new['status']
            if status_prev != status_new:
                #[4-2-3-2-1-1]: Not Trading -> Trading
                if (status_prev != 'TRADING') and (status_new == 'TRADING'):
                    #[4-2-3-2-1-1-1]: Stream Queue
                    if symbol not in sd and symbol in st:
                        sq.add(symbol)

                #[4-2-3-2-1-2]: Trading -> Not Trading
                if (status_prev == 'TRADING') and (status_new != 'TRADING'):
                    #[4-2-3-2-1-2-1]: First Open TS Search Queue
                    if symbol in fotsq: 
                        del fotsq[symbol]
                    #[4-2-3-2-1-2-2]: Stream Queue
                    if symbol in sq:        
                        sq.remove(symbol)

                #[4-2-3-2-1-3]: Update Record
                update = {'id':    ('status',),
                          'value': status_new}
                updates.append(update)
                currencyInfo_prev['status'] = status_new

            #---[4-2-3-2-1]: Filters <TO BE IMPLEMENTED>
            for marketFilter in currencyInfo_new['filters']:
                pass

            #---[4-2-3-2-1]: Precisions <TO BE IMPLEMENTED>
            pass

            #[4-2-3-2-3]: Updates Announcement
            if updates:
                self.ipcA.sendFAR(targetProcess  = 'DATAMANAGER', 
                                  functionID     = 'onCurrencyInfoUpdate', 
                                  functionParams = {'symbol': symbol, 
                                                    'infoUpdates': updates}, 
                                  farrHandler    = None)

        #[5]: Update symbols set
        self.__binance_MarketExchangeInfo_Symbols_Set = symbols_new

        #[6]: Record the last market exhange info read minute
        self.__binance_MarketExchangeInfo_LastRead_intervalN = t_current_intervalN

        #[7]: Return 'True' to indicate successful market exchange info read
        return True
    
    def __checkAPIRateLimit(self, limitType, weight, extraOnly = False, apply = True, printUpdated = True):
        #[1]: Rate Limits Check
        if self.__marketRESTBlocked():
            _diagnostic('api_cooldown_deferred', stage = 'rate_limit')
            return False
        if self.__binance_MarketExchangeInfo_RateLimits is None:
            return None

        #[2]: Test
        testPass = True
        for rateLimit in self.__binance_MarketExchangeInfo_RateLimits[limitType]:
            limit_maxEffective = int(rateLimit['limit']/self.config_BinanceAPI['rateLimitIPSharingNumber'])
            if extraOnly:
                limit_maxEffective -= rateLimit['interval_sec']
                limit_maxEffective -= len(self.__binance_activatedAccounts_LocalIDs)*5*int(rateLimit['interval_sec']*1e9/_BINANCE_ACCOUNTDATAREADINTERVAL_MIN_NS)
                limit_maxEffective -= len(self.__binance_createdOrders)             *1*int(rateLimit['interval_sec']*1e9/_BINANCE_CREATEDORDERCHECKINTERVAL_NS)
            if (limit_maxEffective <= rateLimit['tracker_usedLimit']+weight):
                testPass = False
                break

        #[3]: Result Handling
        if testPass and apply:
            logUpdated = printUpdated and weight != 0
            comment = "" if logUpdated else None
            for rateLimit in self.__binance_MarketExchangeInfo_RateLimits[limitType]:
                rateLimit['tracker_usedLimit'] += weight
                if logUpdated:
                    limit_maxEffective_withExtra = int(rateLimit['limit']/self.config_BinanceAPI['rateLimitIPSharingNumber'])
                    comment += f"\n * [{limitType}-{rateLimit['interval_sec']}]: {rateLimit['tracker_usedLimit']}/{limit_maxEffective_withExtra}"
            if logUpdated: self.__logger(message = f"API Used RateLimit Updated{comment}", logType = 'Update', color = 'light_yellow')

        #[4]: Result Return
        _diagnostic('api_request_weight', weight if testPass and apply else 0, stage = limitType)
        if not testPass:
            _diagnostic('api_rate_limit_deferred', stage = limitType)
        return testPass





    #---WebSocket
    def __initializeStreamingDataForSymbol(self, symbol):
        #[1]: Streaming Data Initialization
        mei_symbol = self.__binance_MarketExchangeInfo_Symbols[symbol]
        sd = {'connectionID_MAIN':    None,
              'connectionID_EXPIRED': None,
              'pricePrecision':       mei_symbol['pricePrecision'],
              'quantityPrecision':    mei_symbol['quantityPrecision'],
              'quotePrecision':       mei_symbol['quotePrecision'],
              'klines':               {'klines':    dict(), 'waitingFetch': False, 'buffer': [], 'lastStream': None, 'lastInterval': None},
              'depths':               {'depths':    dict(), 'waitingFetch': False, 'buffer': [], 'lastStream': None, 'lastInterval': None, 'lastIntervalSnap': 0, 'recoveryUntilTS': None, 'dMap_bids': dict(), 'dMap_asks': dict(), 'dMap_bids_plMax': None, 'dMap_asks_plMin': None},
              'aggTrades':            {'aggTrades': dict(), 'waitingFetch': False, 'buffer': [], 'lastStream': None, 'lastInterval': None},
              'metrics':              {'metrics':   dict(), 'waitingFetch': False, 'buffer': [], 'lastStream': None, 'lastInterval': None, 'pollingStandBy': None, 'pollingRetry': None},
              'updatedTypes':         0b0000, 
              'lastAnnounced_ns':     0,
              'fetchPriority':        2,
              'subscriptions':        None}
        self.__binance_TWM_StreamingData[symbol] = sd

        #[2]: Subscription
        subsBackup = self.__binance_TWM_StreamingData_SubscriptionsBackUp.pop(symbol, None)
        if subsBackup is not None:
            sd['subscriptions'] = subsBackup
        else:
            sd['subscriptions'] = [{'subscriber':     'DATAMANAGER',
                                    'subscriptionID': None,
                                    'fID_kline':      'onKlineStreamReceival',
                                    'fID_depth':      'onDepthStreamReceival',
                                    'fID_aggTrade':   'onAggTradeStreamReceival',
                                    'fID_metric':     'onMetricStreamReceival',
                                    'closedOnly':     True},
                                   {'subscriber':     'TRADEMANAGER',
                                    'subscriptionID': None,
                                    'fID_kline':      'onKlineStreamReceival',
                                    'fID_depth':      'onDepthStreamReceival',
                                    'fID_aggTrade':   None,
                                    'fID_metric':     None,
                                    'closedOnly':     False}]

    def __processTWMStreamConnections(self):
        #[1]: Instances
        conns  = self.__binance_TWM_Connections
        sQueue = self.__binance_TWM_StreamQueue

        #[2]: Terminate Expired Connections With Empty CheckList
        connIDs_expired = [connID for connID, conn in conns.items() if conn['status'] == TWMSTATUS_EXPIRED and not conn['terminationCheckList']]
        for connID in connIDs_expired:
            self.__terminateTWMStreamConnection(connectionID = connID)

        #[3]: New Connection Generation
        if _BINANCE_TWM_CONNECTIONGENERATIONINTERVAL_NS <= time.perf_counter_ns()-self.__binance_TWM_LastConnectionGeneration_ns: 
            self.__generateTWMStreamConnection()
            self.__binance_TWM_LastConnectionGeneration_ns = time.perf_counter_ns()

        #[4]: Expiration Checks
        #---[4-1]: Restart Flag (If Detected, Renew All Connections)
        if self.__binance_TWM_Restart is not None:
            #[4-1-1]: Logging
            if self.__binance_TWM_Restart == 'OVERFLOW':
                self.__logger(message = f"A TWM Queue Overflow Detected, All Connections Will Be Terminated And Regenerated.",
                              logType = 'Error',
                              color   = 'light_cyan')
            if self.__binance_TWM_Restart == 'UNEXPECTEDERROR':
                self.__logger(message = f"An Unexpected TWM Error Detected, All Connections Will Be Terminated And Regenerated.",
                              logType = 'Error',
                              color   = 'light_cyan')
            #[4-1-2]: Flag Reset
            self.__binance_TWM_Restart = None
            #[4-1-3]: Connections Termination
            for connID in list(conns):
                sQueue.update(conns[connID]['symbols'])
                self.__terminateTWMStreamConnection(connectionID = connID)
            
        #---[4-2]: Periodic Expiration Check & Renewal
        if _BINANCE_TWM_EXPIRATIONCHECKINTERVAL_NS <= time.perf_counter_ns()-self.__binance_TWM_LastExpirationCheck_ns:
            t_current_s         = time.time()
            t_current_intervalN = int(t_current_s/60)
            if self.__binance_TWM_LastRenewal_intervalN < t_current_intervalN:
                for connID, conn in conns.items():
                    #[4-2-2-1]: Connection Conditions Check
                    if conn['status'] != TWMSTATUS_READY:                                       continue
                    if t_current_s-conn['connectionTime'] < _BINANCE_TWM_STREAMRENEWALPERIOD_S: continue
                    #[4-2-2-2]: Expire Connection Check
                    self.__expireTWMStreamConnection(connectionID = connID)
                    #[4-2-2-3]: Timer Update & Logging
                    self.__binance_TWM_LastRenewal_intervalN = t_current_intervalN
                    self.__logger(message = (f"WebSocket Connection Expired For Renewal.\n"
                                             f" * Connection ID: {connID}"),
                                  logType = 'Update', 
                                  color   = 'light_cyan')

            #[4-2-2]: Last Expiration Check Record
            self.__binance_TWM_LastExpirationCheck_ns = time.perf_counter_ns()

    def __generateTWMStreamConnection(self):
        #[1]: Instances & Queue Check
        sQueue   = self.__binance_TWM_StreamQueue
        sTargets = self.__binance_TWM_StreamingTargets
        if not sQueue: return

        #[2]: Symbols Selection
        meis    = self.__binance_MarketExchangeInfo_Symbols
        symbols = []
        while (len(symbols) < _BINANCE_TWM_NSYMBOLSPERCONN) and sQueue: 
            symbol = sQueue.pop()
            if meis[symbol]['status'] != 'TRADING': continue
            if symbol not in sTargets:              continue
            symbols.append(symbol)

        #[3]: Stream Strings
        currencies     = self.__binance_MarketExchangeInfo_Symbols
        pairs_lower    = [(symbol.lower(), currencies[symbol]['contractType'].lower()) for symbol in symbols]
        streams_public = []
        streams_market = []
        streams_market.extend([f"{pair[0]}_{pair[1]}@continuousKline_{KLINTERVAL_STREAM}" for pair in pairs_lower])
        streams_market.extend([f"{pair[0]}@aggTrade"                                      for pair in pairs_lower])
        streams_public.extend([f"{pair[0]}@depth"                                         for pair in pairs_lower])
        
        #[4]: Socket Start Attempt
        #---[4-1]: Connection Instance
        connectionID = time.time_ns()
        connection = {'connectionName_market': None,
                      'connectionName_public': None,
                      'connectionID':          connectionID,
                      'connectionTime':        time.time(),
                      'buffer':                deque(),
                      'symbols':               set(symbols),
                      'status':                TWMSTATUS_PREPARING,
                      'terminationCheckList':  set()}
        nTries          = 0
        connName_market = None
        connName_public = None

        #---[4-2]: Connection Attempt
        while nTries < _BINANCE_WEBSOCKETSTREAMCONNECTIONTRIES_MAX:
            nTries += 1
            if nTries > 1:
                _diagnostic('stream_reconnect_attempts', stage = 'market')
            try:
                connName_market = self.__binance_TWM.start_futures_multiplex_socket(callback        = self.__TWM_getStreamReceiverFunction(connection = connection),
                                                                                    streams         = streams_market,
                                                                                    uid             = str(connectionID),
                                                                                    stream_category = 'market')
                connName_public = self.__binance_TWM.start_futures_multiplex_socket(callback        = self.__TWM_getStreamReceiverFunction(connection = connection),
                                                                                    streams         = streams_public,
                                                                                    uid             = str(connectionID),
                                                                                    stream_category = 'public')
                if connName_market is not None and connName_public is not None:
                    break
            except Exception as e:
                self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Generate A TWM Stream Connection. [{nTries}/{_BINANCE_WEBSOCKETSTREAMCONNECTIONTRIES_MAX}]\n",
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}",
                                         ), 
                              logType = 'Error', 
                              color   = 'light_red')
                time.sleep(_BINANCE_WEBSOCEKTSTREAMCONNECTIONINTERVAL_NS/1e9)

        #---[4-3]: Connection Failure Handling
        if connName_market is None or connName_public is None:
            _incident('stream_manager_failure', stage = 'market')
            sQueue.update(symbols)
            return
        
        #[5]: Upon Successful Connection Generation, Create A Tracker Instance
        #---[5-1]: Connection Name Update
        connection['connectionName_market'] = connName_market
        connection['connectionName_public'] = connName_public
        self.__binance_TWM_Connections[connectionID] = connection

        #---[5-2]: Streaming Symbol Data Formatting
        sds = self.__binance_TWM_StreamingData
        for symbol in symbols:
            #[5-2-1]: Streaming Data Initialization (If Needed)
            if symbol not in sds: 
                self.__initializeStreamingDataForSymbol(symbol = symbol)
            #[5-2-2]: Streaming Data Connection ID Update
            sd = sds[symbol]
            if sd['connectionID_MAIN'] is not None: #This Should Not Happen, But Placed For An Unexpeceted Logic Flaw
                self.__logger(message = (f"A Symbol With Existing Main WebSocket Connection Detected. Developer Attention Advised.\n"
                                         f" * Symbol:                 {symbol}\n"
                                         f" * Existing Connection ID: {sd['connectionID_MAIN']}\n"
                                         f" * New Connection ID:      {connectionID}"
                                         ), 
                              logType = 'Warning',
                              color   = 'light_red')
            sd['connectionID_MAIN'] = connectionID
            
        #---[5-3]: Connection Status Update
        connection['status'] = TWMSTATUS_READY
        _diagnostic('stream_manager_socket_registrations', stage = 'market')
        _incident('stream_manager_failure', recovered = True, stage = 'market')

        #---[5-4]: Message
        self.__logger(message = (f"WebSocket Connection Generated.\n"
                                 f" * Connection ID:     {connectionID}\n"
                                 f" * Number Of Symbols: {len(connection['symbols'])}"
                                 ), 
                      logType = 'Update', 
                      color   = 'light_green')
            
    def __expireTWMStreamConnection(self, connectionID):
        #[1]: Instances
        sds         = self.__binance_TWM_StreamingData
        sQueue      = self.__binance_TWM_StreamQueue
        sTargets    = self.__binance_TWM_StreamingTargets
        connections = self.__binance_TWM_Connections
        connection  = connections[connectionID]

        #[2]: Status Update
        connection['status'] = TWMSTATUS_EXPIRED

        #[3]: Stream Data Connection ID Update
        for symbol in connection['symbols']:
            #[3-1]: Instance
            sd = sds.get(symbol, None)
            if sd is None:
                continue

            #[3-2]: MAIN Connection ID Update (Shoud Originally Be This)
            if sd['connectionID_MAIN'] == connectionID: 
                sd['connectionID_MAIN'] = None
            else:
                self.__logger(message = (f"WebSocket Connection Was Not The Main Connection For A Symbol When Expiring. Ideally This Should Not Have Happened. Developer Attention Advised.\n"
                                         f" * Connection ID: {connectionID}\n"
                                         f" * Symbol:        {symbol}"
                                         ), 
                              logType = 'Warning',
                              color   = 'light_red')

            #[3-3]: EXPIRED Connection ID Update (Should Go Here, And EXPIRED Connection May Not Be Empty If Another Expiration Occurs Before The Last Expiration Is Terminated)
            if sd['connectionID_EXPIRED'] is not None:
                conn_prevExpired_termCL = connections[sd['connectionID_EXPIRED']]['terminationCheckList']
                conn_prevExpired_termCL.discard((symbol, 'kline'))
                conn_prevExpired_termCL.discard((symbol, 'depth'))
                conn_prevExpired_termCL.discard((symbol, 'aggTrade'))
            sd['connectionID_EXPIRED'] = connectionID
            
            #[3-4]: Termination CheckList Update
            connection['terminationCheckList'].update(((symbol, 'kline'), 
                                                       (symbol, 'depth'), 
                                                       (symbol, 'aggTrade')))
            
        #[4]: New Stream Connection Queue Add
        sQueue.update(symbol for symbol in connection['symbols'] if symbol in sTargets)

        #[5]: Console Print
        self.__logger(message = (f"WebSocket Connection Succesfully Expired.\n"
                                 f" * Connection ID:     {connectionID}\n"
                                 f" * Number of Symbols: {len(connection['symbols'])}"
                                 ),
                      logType = 'Update', 
                      color   = 'light_green')

    def __terminateTWMStreamConnection(self, connectionID):
        #[1]: Instances
        sds        = self.__binance_TWM_StreamingData
        connection = self.__binance_TWM_Connections[connectionID]

        #[2]: Socket Stop
        self.__binance_TWM.stop_socket(connection['connectionName_market'])
        self.__binance_TWM.stop_socket(connection['connectionName_public'])

        #[3]: Stream Data Connection ID Update
        nSymbols = len(connection['symbols'])
        for symbol in connection['symbols']:
            sd = sds.get(symbol, None)
            if sd is None: continue
            if   sd['connectionID_MAIN']    == connectionID: sd['connectionID_MAIN']    = None
            elif sd['connectionID_EXPIRED'] == connectionID: sd['connectionID_EXPIRED'] = None

        #[4]: Connection Removal
        del self.__binance_TWM_Connections[connectionID]

        #[5]: Console Print
        self.__logger(message = (f"WebSocket Connection Succesfully Terminated.\n"
                                 f" * Connection ID:     {connectionID}\n"
                                 f" * Number of Symbols: {nSymbols}"
                                 ), 
                      logType = 'Update', 
                      color   = 'light_green')
    




    #---Binance Vision
    def __getBinanceVisionFiles(self, symbol, dataType, range_beg, range_end, firstOnly = False):
        if self.__marketRESTBlocked(symbol):
            return None
        #[1]: Addresses
        url_s3API  = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
        #---[1-1]: Klines
        if dataType == 'kline':
            url_prefix  = f"data/futures/um/daily/klines/{symbol}/1m/"
            name_format = "1m"
        #---[1-2]: Depth
        elif dataType == 'depth':
            url_prefix  = f"data/futures/um/daily/bookDepth/{symbol}/"
            name_format = "bookDepth"
        #---[1-3]: AggTrades
        elif dataType == 'aggTrade':
            url_prefix  = f"data/futures/um/daily/aggTrades/{symbol}/"
            name_format = "aggTrades"
        #---[1-4]: Metrics
        elif dataType == 'metric':
            url_prefix  = f"data/futures/um/daily/metrics/{symbol}/"
            name_format = "metrics"
        #---[1-5]: Unexpected
        else:
            return []

        #[2]: Namespace For XML Decryption From S3
        ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}

        #[3]: Range Setup
        if firstOnly:
            beg_key = ""
            end_key = ""
        else:
            range_beg_dt = datetime.fromtimestamp(range_beg, tz=timezone.utc) - timedelta(days=1)
            range_end_dt = datetime.fromtimestamp(range_end, tz=timezone.utc)
            range_beg = range_beg_dt.strftime("%Y-%m-%d")
            range_end = range_end_dt.strftime("%Y-%m-%d")
            beg_key = f"{url_prefix}{symbol}-{name_format}-{range_beg}.zip"
            end_key = f"{url_prefix}{symbol}-{name_format}-{range_end}.zip.CHECKSUM"

        #[4]: URLs Collection
        allFiles = set()
        marker   = beg_key
        while True:
            #[4-1]: S3 API Request Parameters
            params = {"prefix": url_prefix,
                      "marker": marker}
                      
            #[4-2]: List Request To S3 Server
            try:
                response = self.__callREST(self.__binance_visionSession.get, _stage = 'vision_list', url    = url_s3API,
                                                            params = params,
                                                            timeout = 10)
            except Exception as e:
                self.__logger(message = (f"An Unexpected Error Occurred While Requesting Files List From S3 Server.\n"
                                         f" * Symbol:         {symbol}\n"
                                         f" * Data Type:      {dataType}\n"
                                         f" * First Only:     {firstOnly}\n"
                                         f" * Error Type:     {type(e).__name__}\n"
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"
                                         ), 
                              logType = 'Error',
                              color   = 'light_red')
                if firstOnly: return None
                break
            
            #[4-3]: Status Check
            if response.status_code != 200:
                self.__logger(message = (f"Files List Request To S3 Server Failed While Attempting To Update Binance Vision Availability. User Attention Advised\n"
                                         f" * Symbol:      {symbol}\n"
                                         f" * Data Type:   {dataType}\n"
                                         f" * First Only:  {firstOnly}\n"
                                         f" * Status Code: {response.status_code}"
                                         ), 
                              logType = 'Warning',
                              color   = 'light_red')
                if firstOnly: return None
                break
                
            #[4-4]: Convert HTML/XML to Tree Structure
            root = ET.fromstring(response.text)
            
            #[4-5]: Keys Collection
            contents_list = root.findall('s3:Contents', ns)
            if not contents_list: break
            lastFile    = ""
            reached_end = False
            for contents in contents_list:
                lastFile = contents.find('s3:Key', ns).text
                #[4-5-1]: Beg Check
                if beg_key and lastFile <= beg_key:
                    continue
                #[4-5-2]: End Check
                if end_key and end_key < lastFile:
                    reached_end = True
                    break
                #[4-5-3]: File Collection
                allFiles.add(lastFile)
                #[4-5-4]: First Only Check
                if firstOnly and lastFile.endswith('.CHECKSUM') and lastFile.replace('.CHECKSUM', '') in allFiles:
                    reached_end = True
                    break
            if reached_end:
                break
                    
            #[4-6]: Truncation Check & Marker Update
            is_truncated_elem = root.find('s3:IsTruncated', ns)
            is_truncated = False
            if is_truncated_elem is not None:
                is_truncated = is_truncated_elem.text.lower() == 'true'
            if is_truncated and lastFile:
                marker = lastFile
            else:
                break
                
        #[5]: Filter And Find Those Only With .CHECKSUM
        allFiles_mainWithCheckSum = []
        for file in sorted(list(allFiles)):
            #[5-1]: Check If Is The Main
            if not file.endswith('.zip'):
                continue

            #[5-2]: Check CHECKSUM Existence
            file_checkSum = file + ".CHECKSUM"
            if file_checkSum not in allFiles:
                continue

            #[5-3]: Add To The Filtered List
            allFiles_mainWithCheckSum.append(file)

        #[6]: Return The 
        return allFiles_mainWithCheckSum

    def __downloadBinanceVisionFile(self, file):
        if self.__marketRESTBlocked():
            return None
        #[1]: Instances
        bv     = self.__binance_visionSession
        logger = self.__logger

        #[2]: URLs
        url_base     = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
        url_zip      = url_base + file
        url_checksum = url_zip + ".CHECKSUM"

        #[3]: Files Download
        try:
            #[3-1]: Download .CHECKSUM File
            response_checkSum = self.__callREST(bv.get, _stage = 'vision_checksum', url = url_checksum, timeout = 10)
            if response_checkSum.status_code != 200:
                logger(message = (f"A CHECKSUM File Download From Binance Vision Failed.\n"
                                  f" * File:        {url_zip}\n"
                                  f" * Status Code: {response_checkSum.status_code}"
                                  ), 
                       logType = 'Warning', 
                       color   = 'light_red')
                return None

            #[3-2]: Download .zip File
            response_zip = self.__callREST(bv.get, _stage = 'vision_download', url = url_zip, timeout = 30)
            if response_zip.status_code != 200:
                logger(message = (f"A ZIP File Download From Binance Vision Failed.\n"
                                  f" * File:        {url_zip}\n"
                                  f" * Status Code: {response_zip.status_code}"
                                  ), 
                       logType = 'Warning', 
                       color   = 'light_red')
                return None
            
            #[3-3]: Extract Data
            hash_expected = response_checkSum.text.strip().split()[0]
            file_zipBytes = response_zip.content
            _diagnostic('market_archive_bytes', len(file_zipBytes), stage = 'download')

        except Exception as e:
            logger(message = (f"An Unexpeceted Error Occurred While Attempting To Download A File From Binance Vision.\n"
                              f" * File:  {file}\n"
                              f" * Error: {e}\n"
                              f" * Trace: {traceback.format_exc()}"), 
                   logType = 'Error', 
                   color   = 'light_red')
            return None
        
        #[4]: Integrity Check
        try:
            #[4-1]: Get Actual Hash
            hasher = hashlib.sha256()
            hasher.update(file_zipBytes)
            hash_actual = hasher.hexdigest()

            #[4-2]: Check The Hashes
            if hash_expected != hash_actual:
                logger(message = (f"A Data Integrity Test Failed For A File Downloaded From Binance Vision.\n"
                                  f" * Target:        {file}\n"
                                  f" * Expected Hash: {hash_expected}\n"
                                  f" * Actual Hash:   {hash_actual}"), 
                       logType = 'Error', 
                       color   = 'light_red')
                return None
            
        except Exception as e:
            logger(message = (f"An Unexpeceted Error Occurred While Attempting To Verify Integrity Of A File Downloaded From Binance Vision.\n"
                              f" * File:  {file}\n"
                              f" * Error: {e}\n"
                              f" * Trace: {traceback.format_exc()}"), 
                   logType = 'Error', 
                   color   = 'light_red')
            return None
        
        #[5]: Return Result
        return file_zipBytes





    #---First Open TS Search
    def __updateFirstOpenTSSearchQueues(self):
        #[1]: Timer Check
        t_current_ns = time.time_ns()
        t_current_s  = int(t_current_ns/1e9)
        if t_current_ns-self.__binance_firstOpenTSSearchQueue_lastUpdated_ns < _BINANCE_FIRSTKLINEOPENTSSEARCHQUEUEUPDATEINTERVAL_NS:
            return
        
        #[2]: Instances
        sReqs   = self.__binance_firstOpenTSSearchRequests
        sQueues = self.__binance_firstOpenTSSearchQueue
        meis    = self.__binance_MarketExchangeInfo_Symbols

        #[3]: Queues Update
        for symbol, requests in sReqs.items():
            #[3-1]: Status Check
            if meis[symbol]['status'] != 'TRADING': continue
            #[3-2]: Queue Add
            for target, request in requests.items():
                if request is None:                     continue
                if t_current_s < request['_waitUntil']: continue
                if symbol not in sQueues: sQueues[symbol] = {target,}
                else:                     sQueues[symbol].add(target)

        #[4]: Timer Update
        self.__binance_firstOpenTSSearchQueue_lastUpdated_ns = t_current_ns

    def __processFirstOpenTSSearchRequests(self):
        #[1]: Instances
        sReqs         = self.__binance_firstOpenTSSearchRequests
        sQueues       = self.__binance_firstOpenTSSearchQueue
        vExecutor     = self.__binance_visionExecutor
        func_sklfot   = self.__searchKlineFirstOpenTS
        func_gbvf     = self.__getBinanceVisionFiles
        func_dbvf     = self.__downloadBinanceVisionFile
        func_gnitt    = auxiliaries.getNextIntervalTickTimestamp
        func_sendFARR = self.ipcA.sendFARR

        #[2]: FirstOpenTS Search
        t_current_s       = int(time.time_ns()/1e9)
        symbols_processed = []
        for symbol in sQueues:
            if self.__marketRESTBlocked(symbol):
                continue
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                #[2-2]: Queue Check
                if target not in sQueues[symbol]: continue
                request = sReqs[symbol][target]

                #[2-3]: Files Search
                if request['_status'] == 'pending':
                    if target == 'kline':
                        firstMinute_s = func_sklfot(symbol = symbol)
                        if firstMinute_s is None: 
                            request['_waitUntil'] = max(request['_waitUntil'], func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, timestamp = t_current_s, nTicks = 1))
                            symbols_processed.append((symbol, target, False))
                            continue
                    else:
                        request['_status'] = 'GBVF_waiting'
                        vFuture = vExecutor.submit(func_gbvf, 
                                                   symbol    = symbol,
                                                   dataType  = target,
                                                   range_beg = None,
                                                   range_end = None,
                                                   firstOnly = True)
                        request['_GBVFFuture'] = vFuture
                        continue

                #[2-4]: If Waiting GBVF
                elif request['_status'] == 'GBVF_waiting':
                    #[2-4-1]: Result Arrival Check
                    gbvfFuture = request['_GBVFFuture']
                    if not gbvfFuture.done():
                        continue
                    #[2-4-2]: Result Arrived
                    data = gbvfFuture.result()
                    #---[2-4-2-1]: Failure Handling
                    if not data:
                        request['_GBVFFuture'] = None
                        request['_status']     = 'pending'
                        if data is None: request['_waitUntil']  = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, timestamp = t_current_s, nTicks = 1)
                        else:            request['_waitUntil']  = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1h, timestamp = t_current_s, nTicks = 1)
                        symbols_processed.append((symbol, target, False))
                        continue
                    #---[2-4-2-2]: Successful Fetch
                    firstFile = data[0]
                    request['_status'] = 'DBVF_waiting'
                    vFuture = vExecutor.submit(func_dbvf,
                                               file = firstFile)
                    request['_DBVFFuture'] = vFuture
                    continue

                #[2-5]: If Waiting DBVF
                elif request['_status'] == 'DBVF_waiting':
                    #[2-5-1]: Still Waiting
                    dbvfFuture = request['_DBVFFuture']
                    if not dbvfFuture.done():
                        continue
                    #[2-5-2]: Result Arrived
                    data = dbvfFuture.result()
                    #---[2-5-2-1]: Failure Handling
                    if data is None:
                        request['_DBVFFuture'] = None
                        request['_status']     = 'GBVF_waiting'
                        request['_waitUntil']  = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, timestamp = t_current_s, nTicks = 1)
                        symbols_processed.append((symbol, target, False))
                        continue
                    #---[2-5-2-2]: Zip File Read
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        with z.open(z.namelist()[0]) as f:
                            text_f = io.TextIOWrapper(f, encoding='utf-8')
                            reader = csv.reader(text_f)
                            rows = (row for row in reader if row)
                            firstRow = next(rows, None)
                            if firstRow is None:
                                raise IndexError('list index out of range')
                            #---[2-5-2-3]: Header Removal (First Nonempty Row Only)
                            if target == 'depth':
                                try:               float(firstRow[1])
                                except ValueError: firstRow = None
                            elif target == 'aggTrade':
                                try:               int(firstRow[5])
                                except ValueError: firstRow = None
                            elif target == 'metric':
                                try:               datetime.strptime(firstRow[0], "%Y-%m-%d %H:%M:%S")
                                except ValueError: firstRow = None
                            data = rows if firstRow is None else chain((firstRow,), rows)
                            #---[2-5-2-4]: First Open TS Extraction (Do Not Retain CSV Rows)
                            if target == 'depth':
                                firstTime_s   = min(int(datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()) for row in data)
                                firstMinute_s = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, timestamp = firstTime_s, nTicks = 0)
                            elif target == 'aggTrade':
                                firstTime_s   = min(int(row[5]) for row in data) // 1000
                                firstMinute_s = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, timestamp = firstTime_s, nTicks = 0)
                            elif target == 'metric':
                                firstTime_s   = min(int(datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()) for row in data)
                                firstMinute_s = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_5m, timestamp = firstTime_s, nTicks = 0)

                #[2-6]: Finally
                func_sendFARR(targetProcess  = request['requester'], 
                              functionResult = {'symbol':      symbol, 
                                                'target':      target,
                                                'firstOpenTS': firstMinute_s}, 
                              requestID      = request['requestID'])
                symbols_processed.append((symbol, target, True))

        #[3]: Processed Symbols Handling
        self.__handleProcessedFirstOpenTSRequestsAndQueues(symbols_processed = symbols_processed)

    def __applyFirstOpenTSErrorFetchBlock(self, symbol, error):
        skipGlobalBlock = self.__applyRESTError(error, symbol)
        if (isinstance(error, binance.exceptions.BinanceAPIException)
                and type(getattr(error, 'code', None)) is int and error.code in (-1121, -1122)):
            status = getattr(error, 'status_code', None)
            headers = getattr(getattr(error, 'response', None), 'headers', None)
            known = (isinstance(headers, (dict, requests.structures.CaseInsensitiveDict))
                     and all(isinstance(header, str) for header in headers))
            retryPresent = any(header.lower() == 'retry-after' for header in headers) if known else 'unknown'
            self.__logger(message = (f"First Open TS Invalid Symbol Status Error Classification\n"
                                     f" * Symbol:                    {symbol}\n"
                                     f" * HTTP Status:               {status if type(status) is int else 'unknown'}\n"
                                     f" * Retry-After Present:       {retryPresent}\n"
                                     f" * Global Fetch Block Skipped: {skipGlobalBlock}"),
                          logType = 'Diagnostic', color = 'light_yellow')

    def __searchKlineFirstOpenTS(self, symbol):
        #[1]: Fetch Block Check
        if self.__binance_fetchBlock or self.__marketRESTBlocked(symbol): return None

        #[2]: Instances
        func_logger     = self.__logger
        func_checkAPIRL = self.__checkAPIRateLimit
        func_fhk        = lambda **params: self.__callREST(self.__binance_client_default.futures_historical_klines, _stage = 'first_open', _market = True, **params)
        func_gnitt      = auxiliaries.getNextIntervalTickTimestamp
        
        #[3]: Search Process
        ts_firstMonth  = None
        ts_firstDay    = None
        ts_firstHour   = None
        ts_firstMinute = None
        ts_target_beg = _BINANCE_FUTURESSTART_YEAR_TIMESTAMP
        ts_target_end = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1M, 
                                   timestamp  = ts_target_beg, 
                                   nTicks     = 96)-1
        t_current_ns = time.time_ns()
        t_current_s  = int(t_current_ns/1e9)
        
        #---[3-1]: Find the first month (Check every 8 years (= 96 months, largest year multiple under 100), for the first monthly kline since the BINANCE FUTURES market open year)
        while ts_firstMonth is None:
            #[3-1-1]: Check API Rate Limit
            if not func_checkAPIRL(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = True, apply = True):
                return None
            #[3-1-2]: Try Klines Fetch
            try: fetchedKlines = func_fhk(symbol        = symbol, 
                                          interval      = binance.Client.KLINE_INTERVAL_1MONTH, 
                                          start_str     = ts_target_beg*1000, 
                                          end_str       = ts_target_end*1000, 
                                          limit         = 99, 
                                          verifyFirstTS = False)
            except Exception as e:
                fetchedKlines = None
                func_logger(message = (f"An Unexpected Error Occurred While Attempting To Fetch Klines For A First Open TS Search\n"
                                       f" * Symbol:         {symbol}\n"
                                       f" * Error:          {e}\n"
                                       f" * Detailed Trace: {traceback.format_exc()}"),
                            logType = 'Error', 
                            color   = 'light_red')
                self.__applyFirstOpenTSErrorFetchBlock(symbol, e)
                return None
            #[3-1-3]: Check Fetch Result
            if fetchedKlines is None:
                return None
            if fetchedKlines:
                ts_firstMonth = int(fetchedKlines[0][0]/1000)
                break
            else:
                ts_target_beg = ts_target_end+1
                ts_target_end = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1M, 
                                           timestamp  = ts_target_beg, 
                                           nTicks     = 96)-1
                if t_current_s < ts_target_beg:
                    return None

        #---[3-2]: Find the first day within the first month
        #------[3-2-1]: Check API Rate Limit
        if not func_checkAPIRL(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = True, apply = True):
            return None
        #------[3-2-2]: Try Klines Fetch
        ts_target_beg = ts_firstMonth
        ts_target_end = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1M, 
                                   timestamp  = ts_target_beg, 
                                   nTicks     = 1)-1
        try: fetchedKlines = func_fhk(symbol    = symbol, 
                                      interval  = binance.Client.KLINE_INTERVAL_1DAY, 
                                      start_str = ts_target_beg*1000, 
                                      end_str   = ts_target_end*1000, 
                                      limit     = 99, 
                                      verifyFirstTS = False)
        except Exception as e:
            fetchedKlines = None
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Fetch Klines For A First Open TS Search\n"
                                   f" * Symbol:         {symbol}\n"
                                   f" * Error:          {e}\n"
                                   f" * Detailed Trace: {traceback.format_exc()}"),
                        logType = 'Error', 
                        color   = 'light_red')
            self.__applyFirstOpenTSErrorFetchBlock(symbol, e)
            return None
        #------[3-2-3]: Check Fetch Result
        if not fetchedKlines:
            return None
        ts_firstDay = int(fetchedKlines[0][0]/1000)

        #---[3-3]: Find the first hour within the first day
        #------[3-3-1]: Check API Rate Limit
        if not func_checkAPIRL(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = True, apply = True):
            return None
        #------[3-3-2]: Try Klines Fetch
        ts_target_beg = ts_firstDay
        ts_target_end = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1h, 
                                   timestamp  = ts_target_beg, 
                                   nTicks     = 24)-1
        try: fetchedKlines = func_fhk(symbol    = symbol, 
                                      interval  = binance.Client.KLINE_INTERVAL_1HOUR, 
                                      start_str = ts_target_beg*1000, 
                                      end_str   = ts_target_end*1000, 
                                      limit     = 99, 
                                      verifyFirstTS = False)
        except Exception as e:
            fetchedKlines = None
            self.__applyFirstOpenTSErrorFetchBlock(symbol, e)
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Fetch Klines For A First Open TS Search\n"
                                   f" * Symbol:         {symbol}\n"
                                   f" * Error:          {e}\n"
                                   f" * Detailed Trace: {traceback.format_exc()}"),
                        logType = 'Error', 
                        color   = 'light_red')
            return None
        #------[3-3-3]: Check Fetch Result
        if not fetchedKlines:
            return None
        ts_firstHour = int(fetchedKlines[0][0]/1000)

        #---[3-4]: Find the first minute within the first hour
        #------[3-4-1]: Check API Rate Limit
        if not func_checkAPIRL(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = True, apply = True):
            return None
        #------[3-4-2]: Try Klines Fetch
        ts_target_beg = ts_firstHour
        ts_target_end = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1m, 
                                   timestamp  = ts_target_beg, 
                                   nTicks     = 60)-1
        try: fetchedKlines = func_fhk(symbol    = symbol, 
                                      interval  = binance.Client.KLINE_INTERVAL_1MINUTE, 
                                      start_str = ts_target_beg*1000, 
                                      end_str   = ts_target_end*1000, 
                                      limit     = 99, 
                                      verifyFirstTS = False)
        except Exception as e:
            fetchedKlines = None
            self.__applyFirstOpenTSErrorFetchBlock(symbol, e)
            func_logger(message = (f"An Unexpected Error Occurred While Attempting To Fetch Klines For A First Open TS Search\n"
                                   f" * Symbol:         {symbol}\n"
                                   f" * Error:          {e}\n"
                                   f" * Detailed Trace: {traceback.format_exc()}"),
                        logType = 'Error', 
                        color   = 'light_red')
            return None
        #------[3-4-3]: Check Fetch Result
        if not fetchedKlines:
            return None
        ts_firstMinute = int(fetchedKlines[0][0]/1000)

        #[4]: Return Result
        return ts_firstMinute

    def __handleProcessedFirstOpenTSRequestsAndQueues(self, symbols_processed):
        #[1]: Instances
        sReqs   = self.__binance_firstOpenTSSearchRequests
        sQueues = self.__binance_firstOpenTSSearchQueue

        #[2]: Processed Symbols Handling
        for symbol, target, complete in symbols_processed:
            #[2-1]: Queues
            sQueues[symbol].remove(target)
            if not sQueues[symbol]: del sQueues[symbol]
            #[2-2]: Requests
            if not complete: continue
            sReqs[symbol][target] = None
            if all(req is None for req in sReqs[symbol].values()):
                del sReqs[symbol]





    #---Fetch Processing
    def __addFetchRequest(self, symbol, target, cause, requestParams):
        #[1]: Fetch Type Check
        if target not in ('kline', 'depth', 'aggTrade', 'metric'):
            return

        #[2]: Cause Check
        if cause not in ('stream', 'poll', 'dm'):
            return

        #[3]: Fetch Request Tracker Setup (If needed)
        if _diagnosticsEnabled() and cause == 'stream':
            state = getattr(self, '_BinanceAPIManager__binance_TWM_StreamingData', {}).get(symbol, {}).get(f'{target}s', {})
            reason = 'initial_sync' if state.get('lastStream') is None else 'gap'
            _diagnostic('market_recovery_requests', symbol = symbol, stage = target, reason = reason)
            if reason == 'gap':
                _incident('market_stream_fetch_pending', symbol = symbol, stage = target)
        frs = self.__binance_fetchRequests
        if symbol not in frs: frs[symbol] = dict()
        frs_symbol = frs[symbol]
        rID        = (target, cause)

        #[4]: Request Generation
        if rID not in frs_symbol: frs_symbol[rID] = deque()
        newReq = {'cause':                cause,
                  'requestID':            requestParams['requestID'],
                  'fetchTargetRangeType': requestParams['fetchTargetRangeType'],
                  'fetchTargetRanges':    requestParams['fetchTargetRanges'].copy(),
                  '_status':              'pending',
                  '_GBVFFuture':          None,
                  '_GBVFResult':          None,
                  '_tasks':               None}
        if cause == 'dm':
            newReq['recentRecovery'] = target == 'metric' and requestParams.get('recentRecovery', False) is True
            newReq['_queuedAt'] = time.monotonic()
            if newReq['recentRecovery']:
                self.__recentRecoveryPending = getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0)+1
        frs_symbol[rID].append(newReq)

        #[5]: Symbols Caused By Stream Or Poll
        if cause in ('stream', 'poll'):
            self.__binance_fetchRequests_ByStreamPoll.add(symbol)

        #[6]: Update Fetch Handler Priortization
        sds     = self.__binance_TWM_StreamingData
        frs_sbp = self.__binance_fetchRequests_SymbolsByPriority
        fetchPriority = sds[symbol]['fetchPriority'] if symbol in sds else 2
        for fp, symbols in frs_sbp.items():
            if fp == fetchPriority:   continue
            if symbol not in symbols: continue
            symbols.remove(symbol)
        frs_sbp[fetchPriority].add(symbol)
    
    def __isFetchRequestReady(self, target, cause, request):
        if target != 'metric' or request['_status'] != 'handleTasks':
            return True
        if (not self.__binance_fetchBlock
                and (getattr(self, '_BinanceAPIManager__metricRESTThrottle', None) is None
                     or self.__getMetricRESTReadyAt(cause) <= time.monotonic())):
            return True
        # Only pending REST work waits. Results may still be collected and
        # formatted, but DM dispatch must remain behind its unfinished head.
        tasks = request['_tasks']
        handling = sum(task['status'] not in ('pending', 'complete') for task in tasks)
        recoveryScheduling = cause == 'dm' and bool(getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0))
        handlingLimit = (1 if request.get('recentRecovery', False) else 18) if recoveryScheduling else 19
        blocked = False
        taskIndex = -1
        for task in tasks:
            status = task['status']
            if status == 'complete':
                continue
            taskIndex += 1
            if status == 'pending':
                if task['source'] != 'REST':
                    headRetry = cause == 'dm' and taskIndex == 0 and (handling == 19
                                or recoveryScheduling and (request.get('recentRecovery', False) or handling == 18))
                    if handling < handlingLimit or headRetry:
                        return True
            elif status == 'fetched':
                return True
            elif status == 'waitingResult':
                future = task.get('future')
                if future is not None and future.done():
                    return True
            elif not blocked:
                return True
            blocked = cause == 'dm'
        return not tasks or all(task['status'] == 'complete' for task in tasks)

    def __hasReadyFetchRequest(self, symbol, streamPollOnly = False):
        if self.__marketRESTBlocked(symbol):
            return False
        if (not self.__binance_fetchBlock
                and (getattr(self, '_BinanceAPIManager__metricRESTThrottle', None) is None
                     or self.__getMetricRESTReadyAt('dm') <= time.monotonic())):
            return True
        requests = self.__binance_fetchRequests[symbol]
        requestIDs = _BINANCE_FETCHREQUESTIDS_STREAMPOLL
        if not streamPollOnly and not self.__binance_fetchRequests_dmCausePause:
            requestIDs += _BINANCE_FETCHREQUESTIDS_DM
        for target, cause in requestIDs:
            queue = requests.get((target, cause))
            if queue and self.__isFetchRequestReady(target, cause, queue[0]):
                return True
            if target == 'metric' and cause == 'dm' and queue:
                if any(request.get('recentRecovery', False) and self.__isFetchRequestReady(target, cause, request)
                       for request in queue):
                    return True
        return False

    def __processFetchRequests(self):
        # First-open discovery runs first, but its pending futures must not block fetching.
        #[2]: Target Selection (From the Priority 0 -> 2, First Detected Symbol)
        sd          = self.__binance_TWM_StreamingData
        frs_sbp     = self.__binance_fetchRequests_SymbolsByPriority
        frs_bsp     = self.__binance_fetchRequests_ByStreamPoll
        fetchTarget = None
        streamPollSelected = False
        #---[2-1]: Give Major Priority To Those With Requests Caused By Stream Or Poll
        if frs_bsp:
            for priority in (0, 1, 2):
                symbols = frs_sbp[priority]
                if not symbols:
                    continue
                symbols = symbols & frs_bsp
                for symbol in symbols:
                    if symbol not in sd or not self.__hasReadyFetchRequest(symbol, streamPollOnly = True):
                        continue
                    fetchTarget = (symbol, priority)
                    streamPollSelected = True
                    break
                if fetchTarget is not None:
                    break
        #---[2-2]: Normal Target Selection
        if fetchTarget is None:
            for priority in (0, 1, 2):
                symbols = frs_sbp[priority]
                for symbol in symbols:
                    if symbol not in sd or not self.__hasReadyFetchRequest(symbol):
                        continue
                    fetchTarget = (symbol, priority)
                    break
                if fetchTarget is not None:
                    break
        #---[2-3]: If No Target Exists, Return 
        if fetchTarget is None:
            self.__probeFetchDispatches()
            return

        # Only recent recovery may bypass a DM head; ordinary deque order stays FIFO.
        # Futures remain attached to their original requests while another request runs.
        self.__recentRecoverySelection = None
        self.__recentRecoveryReclaim = False
        self.__recentRecoveryFutureCount = None
        if not streamPollSelected and getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0):
            recovery = getattr(self, '_BinanceAPIManager__recentRecoveryActive', None)
            if recovery is not None:
                queue = self.__binance_fetchRequests.get(recovery[0], {}).get(('metric', 'dm'))
                if (not queue or not any(request is recovery[2] for request in queue)
                        or not self.__isFetchRequestReady('metric', 'dm', recovery[2])):
                    recovery = None
                else:
                    currentPriority = next((fp for fp in (0, 1, 2) if recovery[0] in frs_sbp[fp]), None)
                    recovery = None if currentPriority is None else (recovery[0], currentPriority, recovery[2])
            general = None
            for fp in (0, 1, 2):
                for candidate in frs_sbp[fp]:
                    if candidate not in sd:
                        continue
                    requests = self.__binance_fetchRequests[candidate]
                    queue = requests.get(('metric', 'dm'))
                    if recovery is None and queue:
                        recentRequest = next((request for request in queue if request.get('recentRecovery', False)
                                              and self.__isFetchRequestReady('metric', 'dm', request)), None)
                        if recentRequest is not None:
                            recovery = (candidate, fp, recentRequest)
                    for candidateTarget in ('kline', 'depth', 'aggTrade', 'metric'):
                        queue = requests.get((candidateTarget, 'dm'))
                        if not queue:
                            continue
                        if not self.__isFetchRequestReady(candidateTarget, 'dm', queue[0]):
                            continue
                        if general is None and not queue[0].get('recentRecovery', False):
                            general = (candidate, fp, candidateTarget)
                        break
                    if recovery is not None and general is not None:
                        break
                if recovery is not None and general is not None:
                    break
            self.__recentRecoveryActive = recovery
            chooseRecovery = recovery and (not general or not getattr(self, '_BinanceAPIManager__recentRecoveryLastTurn', False))
            selectedRequest = None
            if recovery or general:
                if chooseRecovery:
                    candidate, fp, _ = recovery
                    candidateTarget = 'metric'
                else:
                    candidate, fp, candidateTarget = general
                fetchTarget = (candidate, fp)
                selectedRequest = recovery[2] if chooseRecovery else self.__binance_fetchRequests[candidate][(candidateTarget, 'dm')][0]
                self.__recentRecoverySelection = (candidate, candidateTarget, selectedRequest)
                self.__recentRecoveryLastTurn = bool(chooseRecovery)

            if ((not chooseRecovery or general is None)
                    and not self.__binance_fetchRequests_dmCausePause):
                owners = []
                recoveryFutureCount = self.__countRecoveryOutstandingFutures(owners = owners)
                self.__recentRecoveryFutureCount = recoveryFutureCount
                # Reclaim on a general turn, leaving the next recent turn available.
                if recoveryFutureCount >= 19:
                    readyOwner = None
                    readyPriority = None
                    for candidate, candidateTarget, request, future in owners:
                        if candidate not in sd or not future.done():
                            continue
                        fp = next((fp for fp in (0, 1, 2) if candidate in frs_sbp[fp]), None)
                        if fp is None:
                            continue
                        if request is selectedRequest:
                            readyOwner = (candidate, fp, candidateTarget, request)
                            break
                        ownerPriority = (fp, ('kline', 'depth', 'aggTrade', 'metric').index(candidateTarget))
                        if readyPriority is None or ownerPriority < readyPriority:
                            readyOwner = (candidate, fp, candidateTarget, request)
                            readyPriority = ownerPriority
                    if readyOwner is not None:
                        candidate, fp, candidateTarget, request = readyOwner
                        fetchTarget = (candidate, fp)
                        self.__recentRecoverySelection = (candidate, candidateTarget, request)
                        self.__recentRecoveryReclaim = True

        #[3]: Target Process
        symbol, priority = fetchTarget
        self.__processSymbolFetchRequests(symbol = symbol)

        #[4]: Cleared Fetch Requests Removal
        frs        = self.__binance_fetchRequests
        frs_symbol = frs[symbol]
        #---[4-1]: If There Still Exists Any Fetch Requests For The Symbol, Check For Any Stream Or Poll Caused Fetch Requests And Remove From The Set If None Is Found.
        if frs_symbol:
            if not any(cause in ('stream', 'poll') for target, cause in frs_symbol):
                frs_bsp.discard(symbol)
        #---[4-2]: If There Still Exists No Fetch Requests For The Symbol, Completely Remove It.
        else:
            del frs[symbol]
            frs_sbp[priority].remove(symbol)
            frs_bsp.discard(symbol)
    
    """ #Kline Structure
    REST API: fetchedKlines[n] = ([0]: t_open, 
                                  [1]: p_open, 
                                  [2]: p_high, 
                                  [3]: p_low, 
                                  [4]: p_close, 
                                  [5]: baseAssetVolume, 
                                  [6]: t_close, 
                                  [7]: quoteAssetVolume, 
                                  [8]: nTrades, 
                                  [9]: baseAssetVolume_takerBuy, 
                                  [10]: quoteAssetVolume_takerBuy, 
                                  [11]: ignore
                                  )
    VISION: fetchedKlines[n] = ([0]: t_open, 
                                [1]: p_open, 
                                [2]: p_high, 
                                [3]: p_low, 
                                [4]: p_close, 
                                [5]: baseAssetVolume, 
                                [6]: t_close, 
                                [7]: quoteAssetVolume, 
                                [8]: nTrades, 
                                [9]: baseAssetVolume_takerBuy, 
                                [10]: quoteAssetVolume_takerBuy, 
                                [11]: ignore
                                )
    STREAM: buffer[n] = ([0]:  openTS,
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
    --->
    SYSTEM: fetchedKlines_formatted[n] = ([0]:  openTS, 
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
    """
    """ #Depth Structure
    REST API: fetchedDepth[n] = (['lastUpdateID']: Last Updated ID, 
                                 ['E']:            Event Time, 
                                 ['T']:            Transaction Time, 
                                 ['bids']:         [[Price, Quantity],],
                                 ['asks']:         [[Price, Quantity],],
                                 )
    VISION: fetchedDepth[n(1~)] = ([0]: timestamp, 
                                   [1]: percentage, (-5, -4, -3, -2, -1, -0.2, 0.2, 1, 2, 3, 4, 5)
                                   [2]: depth, 
                                   [3]: notional
                                   )
    STREAM: buffer[n] = ([0]: aggTID,
                         [1]: tradePrice,
                         [2]: quantity,
                         [3]: maker,
                         [4]: nTrades,
                         [5]: tradeTime
                        )
    --->
    SYSTEM: fetchedDepth_formatted[n] = ([0]:  openTS, 
                                         [1]:  closeTS,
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
    """
    """ #AggTrade Structure
    REST API: fetchedAggTrades[n] = {['a']: Aggregate Trade ID, 
                                     ['p']: Price, 
                                     ['q']: Quantity, 
                                     ['f']: First Trade ID, 
                                     ['l']: Last Trade ID, 
                                     ['T']: Timestamp, 
                                     ['m']: Was The Buyer The Maker? ('SELL' if True, 'BUY' otherwise)
                                     }
    VISION: fetchedAggTrades[n] = ([0]: Aggregate Trade ID,
                                   [1]: Price,
                                   [2]: Quantity,
                                   [3]: First Trade ID,
                                   [4]: Last Trade ID,
                                   [5]: Timestamp,
                                   [6]: Was The Buyer The Maker?  ('SELL' if True, 'BUY' otherwise)
                                   )
    STREAM: buffer[n] = ([0]: aggTID,
                         [1]: tradePrice,
                         [2]: quantity,
                         [3]: maker,
                         [4]: nTrades,
                         [5]: tradeTime
                        )
    --->
    SYSTEM: fetchedAggTrades_formatted[n] = ([0]: openTS,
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
    """
    """ #Metric Structure
        REST API: openInterests[n]   = (['symbol']:               Symbol,
                                        ['sumOpenInterest']:      Sum Open Interest,       <--- Using This
                                        ['sumOpenInterestValue']: Sum Open Interest Value, <--- Using This
                                        ['CMCCirculatingSupply']: CMC Circulating Supply,
                                        ['timestamp']:            Timestamp,
                                       )
                  longShortRatios[n] = (['symbol']:         Symbol,
                                        ['longShortRatio']: Long Short Ratio, <--- Using This
                                        ['longAccount']:    Long Account,
                                        ['shortAccount']:   Short Account,
                                        ['timestamp']:      Timestamp,
                                       )
        VISION: fetchedMetrics[n(1~)] = ([0]: create_time, 
                                         [1]: symbol,
                                         [2]: sum_open_interest,       <--- Using This
                                         [3]: sum_open_interest_value, <--- Using This
                                         [4]: count_toptrader_long_short_ratio,
                                         [5]: sum_toptrader_long_short_ratio,
                                         [6]: count_long_short_ratio,  <--- Using This
                                         [7]: sum_taker_long_short_vol_ratio
                                        )
        STREAM: buffer[n] = ([0]: openTS,
                             [1]: closeTS,
                             [2]: open_interest,
                             [3]: open_interest_value,
                             [4]: long_short_ratio,
                             [5]: closed,
                             [6]: metricType,
                            )
        --->
        SYSTEM: fetchedDepth_formatted[n] = ([0]: openTS, 
                                             [1]: closeTS,
                                             [2]: open_interest,
                                             [3]: open_interest_value,
                                             [4]: long_short_ratio,
                                             [5]: closed,
                                             [6]: metricType
                                            )
        """
    def __processSymbolFetchRequests(self, symbol):
        self.__probeFetchDispatches()
        #[1]: Instances
        frs       = self.__binance_fetchRequests
        vExecutor = self.__binance_visionExecutor
        func_gbvf = self.__getBinanceVisionFiles
        recoveryFutureCount = getattr(self, '_BinanceAPIManager__recentRecoveryFutureCount', None)
        self.__recentRecoveryFutureCount = None

        #[2]: Fetch Request Check (Prioritize Stream Cause)
        frs_symbol = frs[symbol]
        fr         = None
        for rID in _BINANCE_FETCHREQUESTIDS_STREAMPOLL:
            if rID in frs_symbol and self.__isFetchRequestReady(*rID, frs_symbol[rID][0]):
                fr = frs_symbol[rID][0]
                break
        if fr is None and not self.__binance_fetchRequests_dmCausePause:
            selection = getattr(self, '_BinanceAPIManager__recentRecoverySelection', None)
            if selection is None:
                for rID in _BINANCE_FETCHREQUESTIDS_DM:
                    if rID in frs_symbol and self.__isFetchRequestReady(*rID, frs_symbol[rID][0]):
                        fr = frs_symbol[rID][0]
                        break
            elif selection[0] == symbol:
                rID = (selection[1], 'dm')
                if rID in _BINANCE_FETCHREQUESTIDS_DM and rID in frs_symbol:
                    fr = selection[2]
        if fr is None:
            return
        target, cause = rID
        
        #[3]: Fetch Target Change Check
        currentRequest = getattr(self, '_BinanceAPIManager__currentFetchRequest', None)
        if (self.__binance_fetchRequests_currentTarget != (symbol, target, cause)
                or (currentRequest is not None and currentRequest is not fr)):
            recoveryPending = bool(getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0))
            if currentRequest is not None and self.__binance_fetchRequests_currentTarget is not None:
                currentSymbol, currentTarget, currentCause = self.__binance_fetchRequests_currentTarget
                recoveryPending = recoveryPending or not self.__isFetchRequestReady(currentTarget, currentCause, currentRequest)
            interrupted = self.__interruptedDMFetchRequest
            if interrupted is not None and cause == 'dm':
                if interrupted[2] is fr:
                    self.__interruptedDMFetchRequest = None
                    self.__dmPreemptionPreservedFutures += interrupted[3]
                    self.__dmPreemptionSameDMResumes += 1
                else:
                    self.__clearInterruptedDMFetchRequest(preserveFutures = recoveryPending, otherDM = True)
            self.__pauseFetchRequestCurrentTarget(preserveFutures = recoveryPending, nextCause = cause)
        self.__binance_fetchRequests_currentTarget = (symbol, target, cause)
        self.__currentFetchRequest = fr
        if cause == 'dm':
            fr['_lastSelectedAt'] = time.monotonic()
            fr['_selections'] = fr.get('_selections', 0)+1
        recoveryScheduling = cause == 'dm' and bool(getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0))
        recoveryReclaim = recoveryScheduling and getattr(self, '_BinanceAPIManager__recentRecoveryReclaim', False)
        if recoveryScheduling:
            if recoveryFutureCount is None:
                recoveryFutureCount = self.__countRecoveryOutstandingFutures()
        else:
            recoveryFutureCount = 0

        #[4]: If Pending, Check If There Is A Need To Check Data Availability From Binance Vision, And Submit Check Task If Do
        if fr['_status'] == 'pending':
            #[4-1]: If The Fetch Target Range Type Is Timestamp, Check On Binance Vision
            if fr['fetchTargetRangeType'] == 'timestamp':
                if recoveryScheduling and recoveryFutureCount >= 19:
                    return
                vc_range_beg = float('inf')
                vc_range_end = float('-inf')
                for ftRange_beg, ftRange_end in fr['fetchTargetRanges']:
                    if ftRange_beg < vc_range_beg: vc_range_beg = ftRange_beg
                    if vc_range_end < ftRange_end: vc_range_end = ftRange_end
                vFuture = vExecutor.submit(func_gbvf, 
                                           symbol    = symbol,
                                           dataType  = target,
                                           range_beg = vc_range_beg,
                                           range_end = vc_range_end,
                                           firstOnly = False)
                fr['_GBVFFuture'] = vFuture
                fr['_status']     = 'GBVF_waiting'
                return
            #[4-2]: If Not, Move Directly To Tasks Generation
            else:
                fr['_status'] = 'generateTasks'

        #[5]: Waiting GBVF Result
        elif fr['_status'] == 'GBVF_waiting':
            #[5-1]: Result Arrival Check
            gbvfFuture = fr['_GBVFFuture']
            if not gbvfFuture.done():
                return
            #[5-2]: Result Arrived
            data = gbvfFuture.result()
            #---[5-2-1]: Fetch Failed, Go Back To The Pending State
            if data is None:
                fr['_GBVFFuture'] = None
                fr['_status']     = 'pending'
                return
            #---[5-2-2]: Successful Fetch, Generate Fetch Tasks
            fr['_GBVFFuture'] = None
            fr['_GBVFResult'] = data
            fr['_status']     = 'generateTasks'
        
        #[6]: Task Generation
        if fr['_status'] == 'generateTasks':
            fr['_tasks']      = self.__generateFetchTasks(target               = target,
                                                          visionFiles          = fr['_GBVFResult'],
                                                          fetchTargetRangeType = fr['fetchTargetRangeType'],
                                                          fetchTargetRanges    = fr['fetchTargetRanges'])
            fr['_GBVFResult'] = None
            fr['_status']     = 'handleTasks'
    
        #[7]: Task Handling & Completion Check
        if fr['_status'] == 'handleTasks':
            tasks            = fr['_tasks']
            tasks_incomplete = [task for task in tasks if task['status'] != 'complete']
            #[7-1]: Fetch Task Hadling
            nTasks         = len(tasks)
            nCompleteTasks = nTasks-len(tasks_incomplete)
            nHandlingTasks = sum(1 for task in tasks_incomplete if task['status'] != 'pending')
            dispatchBlocked = False
            for taskIndex, task in enumerate(tasks_incomplete):
                #[7-1-1]: Handling Limit Check
                task_status_prev = task['status']
                if (nTasks > 1 and target == 'metric' and task['source'] == 'REST' and task_status_prev == 'pending'
                        and (self.__binance_fetchBlock or self.__getMetricRESTReadyAt(cause) > time.monotonic())):
                    dispatchBlocked = cause == 'dm'
                    continue
                # Leave reclaimed slots available to the next regular/recovery turn.
                if task_status_prev == 'pending' and recoveryReclaim:
                    dispatchBlocked = True
                    continue
                headRetry = cause == 'dm' and taskIndex == 0 and nHandlingTasks == 19
                if recoveryScheduling and not fr.get('recentRecovery', False) and taskIndex == 0 and nHandlingTasks == 18:
                    headRetry = True
                # Later formatted or dummy tasks must not prevent the ordered head
                # from progressing. The global VISION future limit still applies.
                if recoveryScheduling and fr.get('recentRecovery', False) and taskIndex == 0 and task_status_prev == 'pending':
                    headRetry = True
                if task_status_prev == 'pending' and recoveryScheduling:
                    handlingLimit = 1 if fr.get('recentRecovery', False) else 18
                    if nHandlingTasks >= handlingLimit and not headRetry:
                        dispatchBlocked = cause == 'dm'
                        continue
                    if task['source'] == 'VISION' and recoveryFutureCount >= 19:
                        dispatchBlocked = cause == 'dm'
                        continue
                if (task_status_prev == 'pending') and (19 <= nHandlingTasks) and not headRetry:
                    dispatchBlocked = cause == 'dm'
                    continue
                task['_dispatchBlocked'] = dispatchBlocked
                hadFuture = task.get('future') is not None
                #[7-1-2]: Task Handling
                self.__binance_fetchTaskHandlers[(task['source'], target)](symbol           = symbol,
                                                                           cause            = cause,
                                                                           fetchTask        = task, 
                                                                           isLastCompletion = (nTasks == nCompleteTasks+1),
                                                                           requestID        = fr['requestID'])
                if recoveryScheduling:
                    recoveryFutureCount += int(task.get('future') is not None)-int(hadFuture)
                #[7-1-3]: Task Status Update Handling
                task_status = task['status']
                task.pop('_dispatchBlocked', None)
                if cause == 'dm' and task_status != 'complete':
                    dispatchBlocked = True
                if task_status_prev == 'pending' and task_status != 'pending':
                    nHandlingTasks += 1
                elif task_status_prev != 'pending' and task_status == 'pending':
                    nHandlingTasks -= 1
                if task_status == 'complete':
                    nCompleteTasks += 1
                    nHandlingTasks -= 1

            #[7-2]: Request Completion Check & Handling
            if nTasks == nCompleteTasks:
                if cause == 'dm' and not tasks:
                    self.ipcA.sendFARR(targetProcess = 'DATAMANAGER',
                                       functionResult = {'target': target, 'fetchedRange': None, 'status': 'complete', 'data': []},
                                       requestID = fr['requestID'], complete = True)
                #[7-2-1]: Request Clearing
                if fr.get('recentRecovery', False):
                    self.__recentRecoveryPending = max(0, getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0)-1)
                if frs_symbol[rID][0] is fr:
                    frs_symbol[rID].popleft()
                else:
                    completedIndex = next(index for index, request in enumerate(frs_symbol[rID]) if request is fr)
                    del frs_symbol[rID][completedIndex]
                #[7-2-2]: Stream Flag Update
                if cause in ('stream', 'poll'):
                    if not frs_symbol[rID]:
                        self.__binance_TWM_StreamingData[symbol][f'{target}s']['waitingFetch'] = False
                        _incident('market_stream_fetch_pending', recovered = True, symbol = symbol, stage = target)
                        _diagnostic('market_recovery_request_completed', symbol = symbol, stage = target)
                #[7-2-3]: Empty RID Clearing
                if not frs_symbol[rID]: del frs_symbol[rID]
                #[7-2-4]: Current Target Update
                self.__binance_fetchRequests_currentTarget = None
                self.__currentFetchRequest = None

    def __flushMemoryDiagnostics(self, t_current):
        # Metadata only: never traverse row payloads or consume/wait for a future.
        try:
            now = time.monotonic()
            last = getattr(self, '_BinanceAPIManager__memoryDiagnosticLast', None)
            if last is not None and now-last < 30:
                return
            self.__memoryDiagnosticLast = now
            scanStarted = time.perf_counter()
            counts = {'requests': {}, 'tasks': {}, 'futures': {}, 'payload': {},
                      'stream_items': {}, 'buffer_items': {}, 'metric_oi_cache_rows': 0,
                      'dispatch_wait_tasks': 0, 'total_task_count': 0,
                      'inspected_task_count': 0, 'truncated': False}
            interrupted = self.__interruptedDMFetchRequest
            counts['dm_preemption'] = {'preserved_futures': self.__dmPreemptionPreservedFutures+(interrupted[3] if interrupted is not None else 0),
                                       'same_dm_resumes': self.__dmPreemptionSameDMResumes,
                                       'other_dm_fallbacks': self.__dmPreemptionOtherDMFallbacks}
            longWait = {'fields': ['symbol', 'requestID', 'queue_position', 'wait_s', '_status',
                                   'recentRecovery', 'selections', 'last_selected_ago_s', 'is_current', 'task_total'],
                        'threshold_s': 300, 'row_limit': 256, 'per_symbol_limit': 4,
                        'total': 0, 'omitted': 0, 'unsupported_wait': 0, 'rows': []}
            counts['long_wait_metric_dm'] = longWait
            currentSupported = hasattr(self, '_BinanceAPIManager__currentFetchRequest')
            currentRequest = getattr(self, '_BinanceAPIManager__currentFetchRequest', None)

            def increment(group, key, amount = 1):
                group[key] = group.get(key, 0)+amount

            def payload(value, owner, knownRows = False):
                if value is None:
                    return
                if isinstance(value, (bytes, bytearray, memoryview)):
                    increment(counts['payload'], owner+'_bytes', value.nbytes if isinstance(value, memoryview) else len(value))
                elif isinstance(value, (list, tuple, dict, deque)):
                    increment(counts['payload'], owner+('_rows' if knownRows else '_items'), len(value))
                elif isinstance(value, polars.DataFrame):
                    increment(counts['payload'], owner+'_rows', value.height)

            seenFutures = set()

            def future(value, owner):
                if value is None or id(value) in seenFutures:
                    return
                seenFutures.add(id(value))
                # concurrent.futures.Future's already stored fields; result() is forbidden here.
                metadata = getattr(value, '__dict__', {})
                state = metadata.get('_state', 'unknown')
                increment(counts['futures'], owner+'/'+state)
                if state == 'FINISHED':
                    payload(metadata.get('_result'), owner+'/completed_future')

            taskGroups = []
            for symbol, requests in getattr(self, '_BinanceAPIManager__binance_fetchRequests', {}).items():
                for (target, cause), queue in requests.items():
                    owner = target+'/'+cause
                    for request in queue:
                        increment(counts['requests'], owner+'/'+request['_status'])
                        future(request.get('_GBVFFuture'), owner+'/discovery')
                        payload(request.get('_GBVFResult'), owner+'/discovery')
                        tasks = request.get('_tasks')
                        if tasks:
                            counts['total_task_count'] += len(tasks)
                            taskGroups.append((owner, cause, tasks))
                    if target == 'metric' and cause == 'dm':
                        symbolRows = 0
                        for position, request in enumerate(queue):
                            queuedAt = request.get('_queuedAt')
                            if type(queuedAt) not in (int, float) or not 0 <= queuedAt <= now:
                                longWait['unsupported_wait'] += 1
                                continue
                            if now-queuedAt < 300:
                                continue
                            longWait['total'] += 1
                            if symbolRows >= 4 or len(longWait['rows']) >= 256:
                                longWait['omitted'] += 1
                                continue
                            selectedAt = request.get('_lastSelectedAt')
                            selectionAge = (int(now-selectedAt) if type(selectedAt) in (int, float)
                                            and 0 <= selectedAt <= now else None)
                            selections = request.get('_selections')
                            requestID = request.get('requestID')
                            longWait['rows'].append([
                                str(symbol)[:64], requestID if type(requestID) is int else requestID[:128] if type(requestID) is str else None,
                                position, int(now-queuedAt), request.get('_status'),
                                int(request.get('recentRecovery', False) is True), selections if type(selections) is int else None,
                                selectionAge, int(request is currentRequest) if currentSupported else None,
                                len(request.get('_tasks') or ())])
                            symbolRows += 1
            totalTasks = counts['total_task_count']
            if totalTasks:
                sampleStart = getattr(self, '_BinanceAPIManager__memoryDiagnosticTaskCursor', 0) % totalTasks
                groupIndex, taskIndex = 0, sampleStart
                while taskIndex >= len(taskGroups[groupIndex][2]):
                    taskIndex -= len(taskGroups[groupIndex][2])
                    groupIndex += 1
                taskScanStarted = time.perf_counter()
                for _ in range(min(totalTasks, 8192)):
                    if counts['inspected_task_count'] and time.perf_counter()-taskScanStarted >= 0.010:
                        break
                    owner, cause, tasks = taskGroups[groupIndex]
                    task = tasks[taskIndex]
                    source, stage = task['source'], task['status']
                    taskOwner = owner+'/'+source
                    increment(counts['tasks'], taskOwner+'/'+stage)
                    future(task.get('future'), taskOwner)
                    payload(task.get('data'), taskOwner+'/'+stage,
                            knownRows = source == 'REST' and stage == 'formatted')
                    cachedOI = task.get('metricOI')
                    if isinstance(cachedOI, list): counts['metric_oi_cache_rows'] += len(cachedOI)
                    if cause == 'dm' and stage == 'formatted': counts['dispatch_wait_tasks'] += 1
                    counts['inspected_task_count'] += 1
                    taskIndex += 1
                    if taskIndex == len(tasks):
                        taskIndex = 0
                        groupIndex = (groupIndex+1) % len(taskGroups)
                self.__memoryDiagnosticTaskCursor = (sampleStart+counts['inspected_task_count']) % totalTasks
                # Task-derived counts are a rotating partial sample when truncated is true.
                counts['truncated'] = counts['inspected_task_count'] < totalTasks
            for requests in getattr(self, '_BinanceAPIManager__binance_firstOpenTSSearchRequests', {}).values():
                for target, request in requests.items():
                    if request is None:
                        continue
                    increment(counts['requests'], target+'/first_open/'+request['_status'])
                    future(request.get('_GBVFFuture'), target+'/first_open/discovery')
                    future(request.get('_DBVFFuture'), target+'/first_open/download')
            for symbol in getattr(self, '_BinanceAPIManager__binance_TWM_StreamingData', {}).values():
                for container in ('klines', 'depths', 'aggTrades', 'metrics'):
                    data = symbol.get(container, {})
                    increment(counts['stream_items'], container, len(data.get(container, ())))
                    increment(counts['buffer_items'], container, len(data.get('buffer', ())))
                    if container == 'metrics':
                        increment(counts['stream_items'], 'metric_pending_intervals', len(data.get('pendingIntervals', ())))
                    if container == 'depths':
                        increment(counts['stream_items'], 'depth_bid_levels', len(data.get('dMap_bids', ())))
                        increment(counts['stream_items'], 'depth_ask_levels', len(data.get('dMap_asks', ())))
            streamQueue = getattr(self, '_BinanceAPIManager__binance_TWM_StreamQueue', ())
            counts['stream_queue_items'] = len(streamQueue)
            counts['connection_buffer_items'] = sum(len(connection.get('buffer', ())) for connection in
                getattr(self, '_BinanceAPIManager__binance_TWM_Connections', {}).values())
            counts['ack_pending'] = len(getattr(self, '_BinanceAPIManager__fetchDispatches', {}))
            counts['ack_rows'] = getattr(self, '_BinanceAPIManager__fetchDispatchRows', 0)
            evidence = getattr(self, '_BinanceAPIManager__metricRESTEvidence', {})
            counts['cache_items'] = {'metric_evidence': len(evidence.get('entries', {})),
                                     'metric_evidence_dirty': len(evidence.get('dirty', ())),
                                     'depth_price_normalization': self.__normalizeDepthPrice.cache_info().currsize}
            rss, rssError = None, None
            try:
                import psutil
                rss = psutil.Process(os.getpid()).memory_info().rss
            except Exception as error:
                rssError = type(error).__name__
            counts['scan_ms'] = round((time.perf_counter()-scanStarted)*1000, 3)
            self.__logger(message = (f"API Memory Ownership Summary pid={os.getpid()} unix_s={t_current} "
                                     f"rss_bytes={rss} rss_error={rssError} counts={json.dumps(counts, sort_keys=True)}"),
                          logType = 'Diagnostic', color = 'light_yellow')
        except Exception as error:
            try:
                self.__logger(message = f"API Memory Ownership Summary unavailable pid={os.getpid()} unix_s={t_current} error={type(error).__name__}",
                              logType = 'Diagnostic', color = 'light_yellow')
            except Exception:
                pass

    def __countRecoveryOutstandingFutures(self, owners = None):
        count = 0
        for symbol, requests in self.__binance_fetchRequests.items():
            for (target, cause), queue in requests.items():
                for request in queue:
                    future = request.get('_GBVFFuture')
                    if future is not None:
                        count += 1
                    if owners is None:
                        count += sum(task.get('future') is not None for task in request.get('_tasks') or ())
                        continue
                    eligible = cause == 'dm' and (request is queue[0] or request.get('recentRecovery', False))
                    if eligible and future is not None:
                        owners.append((symbol, target, request, future))
                    for task in request.get('_tasks') or ():
                        future = task.get('future')
                        if future is None:
                            continue
                        count += 1
                        if eligible:
                            owners.append((symbol, target, request, future))
        return count

    def __clearInterruptedDMFetchRequest(self, preserveFutures = False, otherDM = False):
        interrupted = self.__interruptedDMFetchRequest
        if interrupted is None:
            return
        self.__interruptedDMFetchRequest = None
        symbol, target, request, preserved = interrupted
        self.__dmPreemptionPreservedFutures += preserved
        queue = self.__binance_fetchRequests.get(symbol, {}).get((target, 'dm'))
        if not queue or queue[0] is not request or preserveFutures:
            return
        # These futures already refused cancellation at preemption; reset without cancelling twice.
        if request['_status'] == 'GBVF_waiting':
            request['_GBVFFuture'] = None
            request['_status']     = 'pending'
        elif request['_status'] == 'handleTasks':
            for task in request['_tasks']:
                if task['source'] != 'VISION':        continue
                if task['status'] != 'waitingResult': continue
                task['future'] = None
                task['status'] = 'pending'
        if otherDM:
            self.__dmPreemptionOtherDMFallbacks += 1

    def __pauseFetchRequestCurrentTarget(self, preserveFutures = False, nextCause = None):
        if nextCause is None:
            self.__clearInterruptedDMFetchRequest(preserveFutures = preserveFutures)
        #[1]: Current Target
        ct = self.__binance_fetchRequests_currentTarget
        if ct is None: return
        symbol, target, cause = ct

        if preserveFutures:
            self.__binance_fetchRequests_currentTarget = None
            self.__currentFetchRequest = None
            return

        #[2]: Pause Request Handling
        fr        = getattr(self, '_BinanceAPIManager__currentFetchRequest', None)
        if fr is None:
            fr = self.__binance_fetchRequests[symbol][(target, cause)][0]
        fr_status = fr['_status']
        preserveRunningFutures = (cause == 'dm' and nextCause in ('stream', 'poll')
                                  and not self.__binance_fetchRequests_dmCausePause)
        preserved = 0

        #---[2-1]: If Is In 'GBVF_waiting' State, Cancel Thread Pool Task If Possible And Bring Back To Pending State
        if fr_status == 'GBVF_waiting':
            cancelled = fr['_GBVFFuture'].cancel()
            if preserveRunningFutures and not cancelled:
                preserved += 1
            else:
                fr['_GBVFFuture'] = None
                fr['_status']     = 'pending'

        #---[2-2]: If Is In 'handleTasks' State, Cancel Thread Pool Tasks If Possible And Bring Back To Pending State
        elif fr_status == 'handleTasks':
            for task in fr['_tasks']:
                if task['source'] != 'VISION':        continue
                if task['status'] != 'waitingResult': continue
                cancelled = task['future'].cancel()
                if preserveRunningFutures and not cancelled:
                    preserved += 1
                else:
                    task['future'] = None
                    task['status'] = 'pending'

        if preserved:
            self.__interruptedDMFetchRequest = (symbol, target, fr, preserved)

        #[3]: Current Target Update
        self.__binance_fetchRequests_currentTarget = None
        self.__currentFetchRequest = None

    def __generateFetchTasks(self, target, visionFiles, fetchTargetRangeType, fetchTargetRanges):
        #[1]: Vision Files Range Check
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp
        interval_1d = auxiliaries.KLINE_INTERVAL_ID_1d
        visionFileRanges = []
        if visionFiles is not None:
            for file in visionFiles:
                #[1-1]: Scan And Extract Date String From The File Name
                match = re.search(r'(\d{4}-\d{2}-\d{2})\.zip$', file)
                if match is None: continue
                #[1-2]: Construct Timestamp Range The File Represents
                date_str = match.group(1)
                date_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                ts_beg = int(date_dt.timestamp())
                ts_end = func_gnitt(intervalID = interval_1d, timestamp = ts_beg, mrktReg = None, nTicks = 1)-1
                #[1-3]: Collect Range Data
                visionFileRange = (file, (ts_beg, ts_end))
                visionFileRanges.append(visionFileRange)

        #[2]: Case Dependent Tasks Generation
        tasks = []
        #---[2-1]: Kline
        if target == 'kline':
            #[2-1-1]: Timestamp Ranged Fetch (VISION & REST) (Cause: DM + Stream)
            if fetchTargetRangeType == 'timestamp':
                #[2-1-1-1]: Generate DBVF (Download Binance Vision File) Tasks
                dbvfTasks, remainingFTRs = self.__generateDBVFTasks(visionFileRanges = visionFileRanges, fetchTargetRanges = fetchTargetRanges)
                for dbvfTask in dbvfTasks:
                    task = {'source':      'VISION',
                            'status':      'pending',
                            'fetchTarget': dbvfTask,
                            'future':      None,
                            'data':        None}
                    tasks.append(task)
                #[2-1-1-2]: Generate REST Tasks (Cause: DM + Stream)
                for ftr in remainingFTRs:
                    task = {'source':      'REST',
                            'status':      'pending',
                            'fetchTarget': ftr,
                            'data':        None}
                    tasks.append(task)

        #---[2-2]: Depth
        elif target == 'depth':
            #[2-2-1]: Timestamp Ranged Fetch (VISION) (Cause: DM Only)
            if fetchTargetRangeType == 'timestamp':
                #[2-2-1-1]: Generate DBVF (Download Binance Vision File) Tasks
                dbvfTasks, remainingFTRs = self.__generateDBVFTasks(visionFileRanges = visionFileRanges, fetchTargetRanges = fetchTargetRanges)
                for dbvfTask in dbvfTasks:
                    task = {'source':      'VISION',
                            'status':      'pending',
                            'dummyFill':   False,
                            'fetchTarget': dbvfTask,
                            'future':      None,
                            'data':        None}
                    tasks.append(task)
                #[2-2-1-2]: Generate Dummy Filling Tasks
                for ftr in remainingFTRs:
                    task = {'source':      'VISION',
                            'status':      'fetched',
                            'dummyFill':   True,
                            'fetchTarget': (None, [ftr,]),
                            'data':        []}
                    tasks.append(task)

            #[2-2-1]: Snapshot Fetch (REST) (Cause: Stream Only)
            elif fetchTargetRangeType == 'snapshot':
                task = {'source':      'REST',
                        'status':      'pending',
                        'fetchTarget': None,
                        'data':        None}
                tasks.append(task)

        #---[2-3]: AggTrade
        elif target == 'aggTrade':
            #[2-3-1]: Timestamp Ranged Fetch (VISION & REST) (Cause: DM Only)
            if fetchTargetRangeType == 'timestamp':
                #[2-3-1-1]: Generate DBVF (Download Binance Vision File) Tasks
                dbvfTasks, remainingFTRs = self.__generateDBVFTasks(visionFileRanges = visionFileRanges, fetchTargetRanges = fetchTargetRanges)
                for dbvfTask in dbvfTasks:
                    task = {'source':      'VISION',
                            'status':      'pending',
                            'dummyFill':   False,
                            'fetchTarget': dbvfTask,
                            'future':      None,
                            'data':        None}
                    tasks.append(task)
                #[2-3-1-2]: Generate Dummy Filling Tasks
                for ftr in remainingFTRs:
                    task = {'source':      'VISION',
                            'status':      'fetched',
                            'dummyFill':   True,
                            'fetchTarget': (None, [ftr,]),
                            'data':        []}
                    tasks.append(task)

            #[2-3-2]: AggTID Ranged Fetch (REST) (Cause: Stream Only)
            elif fetchTargetRangeType == 'timestampBeg_aggTIDEnd':
                task = {'source':      'REST',
                        'status':      'pending',
                        'fetchTarget': ('timestampBeg_aggTIDEnd', list(fetchTargetRanges[0])),
                        'data':        []}
                tasks.append(task)

            #[2-3-3]: AggTID Ranged Fetch (REST) (Cause: Stream Only)
            elif fetchTargetRangeType == 'aggTID':
                task = {'source':      'REST',
                        'status':      'pending',
                        'fetchTarget': ('aggTID', list(fetchTargetRanges[0])),
                        'data':        []}
                tasks.append(task)

        #---[2-4]: Metric
        elif target == 'metric':
            #[2-4-1]: Timestamp Ranged Fetch (VISION & REST) (Cause: DM + Stream)
            if fetchTargetRangeType == 'timestamp':
                #[2-4-1-1]: Generate DBVF (Download Binance Vision File) Tasks
                dbvfTasks, remainingFTRs = self.__generateDBVFTasks(visionFileRanges = visionFileRanges, fetchTargetRanges = fetchTargetRanges)
                for dbvfTask in dbvfTasks:
                    task = {'source':      'VISION',
                            'status':      'pending',
                            'dummyFill':   False,
                            'fetchTarget': dbvfTask,
                            'future':      None,
                            'data':        None}
                    tasks.append(task)

                #[2-4-1-2]: Split Remaining Ranges By REST 28-Day Window
                restCutoff_ts = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = int(time.time())-28*86400, mrktReg = None, nTicks = 0)
                for ftr_beg, ftr_end in remainingFTRs:
                    #---[Fully REST-eligible]
                    if restCutoff_ts <= ftr_beg:
                        task = {'source':      'REST',
                                'status':      'pending',
                                'fetchTarget': (ftr_beg, ftr_end),
                                'data':        None}
                        tasks.append(task)
                    #---[Fully Outside REST Window -> Dummy Fill]
                    elif ftr_end < restCutoff_ts:
                        task = {'source':      'VISION',
                                'status':      'fetched',
                                'dummyFill':   True,
                                'fetchTarget': (None, [(ftr_beg, ftr_end),]),
                                'data':        []}
                        tasks.append(task)
                    #---[Straddles The Boundary -> Split Into Dummy + REST]
                    else:
                        task_dummy = {'source':      'VISION',
                                      'status':      'fetched',
                                      'dummyFill':   True,
                                      'fetchTarget': (None, [(ftr_beg, restCutoff_ts-1),]),
                                      'data':        []}
                        task_rest = {'source':      'REST',
                                     'status':      'pending',
                                     'fetchTarget': (restCutoff_ts, ftr_end),
                                     'data':        None}
                        tasks.extend([task_dummy, task_rest])

        #[3]: Return Result
        return tasks

    def __generateDBVFTasks(self, visionFileRanges, fetchTargetRanges):
        #[1]: Data Preparation
        dbvfTasks         = dict()
        remainingFTRs_raw = []
        remainingFTRs     = []
        vFiles = {ts_beg: (file, ts_end) for file, (ts_beg, ts_end) in visionFileRanges}

        #[2]: Instances
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp
        interval_1d = auxiliaries.KLINE_INTERVAL_ID_1d

        #[3]: Target Range Daily Chunking & Distribution
        for range_beg, range_end in fetchTargetRanges:
            ts_current = range_beg
            while ts_current <= range_end:
                #[3-1]: Get Current Daily Timestamp Range
                ts_daily_beg = func_gnitt(intervalID = interval_1d, timestamp = ts_current, mrktReg = None, nTicks = 0)
                ts_daily_end = func_gnitt(intervalID = interval_1d, timestamp = ts_current, mrktReg = None, nTicks = 1)-1

                #[3-2]: Chunk Range
                chunk_beg = ts_current
                chunk_end = min(range_end, ts_daily_end)

                #[3-3]: Task Generation
                #---[3-3-1]: Corresponding Data Exists On Vision
                if ts_daily_beg in vFiles:
                    file, ts_end = vFiles[ts_daily_beg]
                    if file not in dbvfTasks: dbvfTasks[file] = []
                    dbvfTasks[file].append([chunk_beg, min(chunk_end, ts_end)])
                #---[3-3-2]: Corresponding Data Does Not Exists On Vision
                else:
                    remainingFTRs_raw.append([chunk_beg, chunk_end])

                #[3-4]: Move To Next Daily Tick
                ts_current = ts_daily_end + 1
        dbvfTasks = [(file, ftRanges) for file, ftRanges in dbvfTasks.items()]

        #[4]: Remaining FTRs (REST) Merging
        for ftr in remainingFTRs_raw:
            if not remainingFTRs:
                remainingFTRs.append(ftr)
                continue
            ftr_prev = remainingFTRs[-1]
            if ftr[0] == ftr_prev[1]+1:
                ftr_prev[1] = ftr[1]
            else:
                remainingFTRs.append(ftr)

        #[5]: Return Result
        return dbvfTasks, remainingFTRs
    
    def __handleFetchTask_REST_kline(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Instances
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[2]: pending -> Fetch Klines From REST
        if fetchTask['status'] == 'pending':
            #[2-1]: Fetch Block Check
            if self.__binance_fetchBlock or self.__marketRESTBlocked(symbol):
                return
            
            #[2-2]: Effective Fetch Target Range
            ftr = fetchTask['fetchTarget']
            ftr_end_max = auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL, 
                                                                          timestamp  = ftr[0], 
                                                                          mrktReg    = None,
                                                                          nTicks     = 1000)-1
            ftr_eff = (ftr[0], min(ftr[1], ftr_end_max))

            #[2-3]: API Rate Limit Check
            #---[2-3-1]: Expected Number of Klines
            nKlines_expected = (ftr_eff[1]-ftr_eff[0])//KLINTERVAL_S+1
            if   (  1 <= nKlines_expected) and (nKlines_expected <   100): req_weight =  1; fetchLimit = 99
            elif (100 <= nKlines_expected) and (nKlines_expected <   500): req_weight =  2; fetchLimit = 499
            elif (500 <= nKlines_expected) and (nKlines_expected <= 1000): req_weight =  5; fetchLimit = 1000
            else:                                                          req_weight = 10; fetchLimit = 1500
            #---[2-3-2]: API Rate Limit Check
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, 
                                            weight    = req_weight,
                                            extraOnly = True,
                                            apply     = True):
                self.__binance_fetchBlock = True
                return
        
            #[2-4]: Fetch Attempt & Save Data
            try:
                fetchedKlines = self.__callREST(self.__binance_client_default.futures_historical_klines, _stage = 'futures_historical_klines', _market = True, symbol        = symbol,
                                                                                        interval      = KLINTERVAL_CLIENT, 
                                                                                        start_str     = ftr_eff[0]*1000, 
                                                                                        end_str       = ftr_eff[1]*1000, 
                                                                                        limit         = fetchLimit, 
                                                                                        verifyFirstTS = False)
                fetchTask['data'] = (ftr_eff, fetchedKlines)
            except Exception as e:
                self.__applyRESTError(e, symbol)
                self.__logger(message = (f"An Unexpected Error Ocurred While Attempting To Fetch Klines.\n"
                                        f" * Symbol:         {symbol}\n"
                                        f" * Cause:          {cause}\n"
                                        f" * Error:          {e}\n"
                                        f" * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                            logType = 'Warning', 
                            color   = 'light_red')
                return
            
            #[2-5]: Fetch Target Update
            if not (ftr[0] == ftr_eff[0] and ftr[1] == ftr_eff[1]): fetchTask['fetchTarget'] = (ftr_eff[1]+1, ftr[1])
            else:                                                   fetchTask['fetchTarget'] = None
            
            #[2-6]: Status Update
            fetchTask['status'] = 'fetched'

        #[3]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[3-1]: Instances
            fetchedRange, fetchedKlines = fetchTask['data']
            func_gnitt = auxiliaries.getNextIntervalTickTimestamp

            #[3-2]: Expected Fetched Klines Timestamps
            efkts_expected = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                         mrktReg           = None, 
                                                                         timestamp_beg     = fetchedRange[0], 
                                                                         timestamp_end     = fetchedRange[1], 
                                                                         lastTickInclusive = True)

            #[3-3]: Format Klines 
            fetchedKlines_dict      = {int(kl[0]//1000): kl for kl in fetchedKlines}
            fetchedKlines_formatted = []
            #---[3-3-1]: Expected Klines
            for efkt in efkts_expected:
                kl_raw = fetchedKlines_dict.get(efkt, None)
                #[3-3-1-1]: Expected Not Fetched - Fill With Empty Klines
                if kl_raw is None:
                    kl_dummy = (efkt, 
                                func_gnitt(intervalID = KLINTERVAL, 
                                           timestamp  = efkt, 
                                           mrktReg    = None, 
                                           nTicks     = 1)-1,
                                None,
                                None,
                                None, 
                                None, 
                                None, 
                                None, 
                                None, 
                                None, 
                                None,
                                True,
                                FORMATTEDDATATYPE_EMPTY)
                    fetchedKlines_formatted.append(kl_dummy)
                    self.__logger(message = (f"An Expected Kline Was Not Fetched. The Corresponding Data Will Be Filled With A Dummy Kline, But An User Attention Is Advised.\n"
                                             f" * Symbol:    {symbol}\n"
                                             f" * Cause:     {cause}\n"
                                             f" * Timestamp: {efkt}"
                                            ), 
                                    logType = 'Warning', 
                                    color   = 'light_magenta')
                #[3-3-1-2]: Expected Fetched - Reformat And Save
                else:
                    (tOpen, 
                     pOpen,
                     pHigh,
                     pLow,
                     pClose,
                     vBase,
                     tClose,
                     vQuote,
                     nTrades,
                     vBaseTB,
                     vQuoteTB,
                     ignore
                    ) = kl_raw
                    kl_formatted = (efkt,
                                    int(tClose/1000),
                                    float(pOpen),
                                    float(pHigh),
                                    float(pLow),
                                    float(pClose),
                                    int(nTrades),
                                    float(vBase),
                                    float(vQuote),
                                    float(vBaseTB),
                                    float(vQuoteTB),
                                    True,
                                    FORMATTEDDATATYPE_FETCHED)
                    fetchedKlines_formatted.append(kl_formatted)
                    del fetchedKlines_dict[efkt]
            #---[3-3-2]: Unexpected Klines
            if fetchedKlines_dict:
                for ts_unexpected, kl_unexpected in fetchedKlines_dict.items():
                    self.__logger(message = (f"Unexpected Kline Detected. It will be Disposed, But An User Attention Is Advised"
                                             f" * Symbol:    {symbol}\n"
                                             f" * Cause:     {cause}\n"
                                             f" * Timestamp: {ts_unexpected}"
                                             f" * Kline:     {kl_unexpected}"
                                            ), 
                                    logType = 'Warning',
                                    color   = 'red')
                    
            #[3-4]: Formatted Data Save
            fetchTask['data']   = fetchedKlines_formatted
            fetchTask['status'] = 'formatted'

        #[4]: formatted -> Dispatch Data
        if fetchTask['status'] == 'formatted':
            #[4-1]: Formatted Data
            fetchedKlines_formatted = fetchTask['data']

            #[4-2]: Stream Cause
            if cause == 'stream':
                #[4-2-1]: Buffer Insertion Position Search
                sd_klines_buffer = self.__binance_TWM_StreamingData[symbol]['klines']['buffer']
                idx_insertion    = len(sd_klines_buffer)
                kl_fs_lastOpenTS = fetchedKlines_formatted[-1][KLINDEX_OPENTIME]
                for kl_b_idx, kl_b in enumerate(sd_klines_buffer):
                    if kl_fs_lastOpenTS < kl_b[0]:
                        idx_insertion = kl_b_idx
                        break
                #[4-2-2]: Buffer Insertion
                sd_klines_buffer[idx_insertion:idx_insertion] = fetchedKlines_formatted

            #[4-3]: DM Cause
            elif cause == 'dm':
                if not self.__dispatchHistoryData(fetchTask, 'kline', requestID,
                                                  fetchTask['fetchTarget'] is None and isLastCompletion, False):
                    return

            #[4-4]: Fetch Continuation | Fetch Task Completion Check
            if fetchTask['fetchTarget'] is not None: fetchTask['status'] = 'pending'
            else:                                    fetchTask['status'] = 'complete'

    @staticmethod
    @lru_cache(maxsize = 8192)
    def __normalizeDepthPrice(price):
        if price[0] != '0' and (price[-1] != '0' or '.' not in price):
            return price
        if price[0] != '0':
            return price.rstrip('0').rstrip('.')
        whole, point, fraction = price.partition('.')
        whole = whole.lstrip('0') or '0'
        fraction = fraction.rstrip('0')
        return whole + '.' + fraction if point and fraction else whole

    @staticmethod
    def __isValidTradeIDRange(aggregateID, firstID, lastID):
        return (type(aggregateID) is int and type(firstID) is int and type(lastID) is int
                and 0 <= aggregateID and 0 <= firstID <= lastID)

    @staticmethod
    def __rejectInvalidTradeIDRange():
        raise ValueError('Invalid Aggregate Or Constituent Trade ID Range')

    @staticmethod
    def __metricValue(value):
        if value is None:
            return None
        try:
            value = float(value)
            return value if 0 <= value < _METRIC_VALUE_LIMIT else None
        except (TypeError, ValueError, OverflowError):
            return None

    def __recordMetricRESTEvidence(self, symbol, cause, bucket, result, details,
                                  oiReceivedAt = None, lsReceivedAt = None):
        if cause not in ('poll', 'stream'):
            return
        # Recording and flushing are serialized by the manager's main process loop.
        evidence = getattr(self, '_BinanceAPIManager__metricRESTEvidence', None)
        if evidence is None:
            evidence = {'entries': {}, 'dirty': set(), 'lastFlush': time.time(), 'evicted': 0}
            self.__metricRESTEvidence = evidence
        key = (symbol, cause, bucket)
        entries = evidence['entries']
        if key not in entries:
            if len(entries) >= 256:
                oldest = next((key for key in entries if key not in evidence['dirty']), next(iter(entries)))
                if oldest in evidence['dirty']:
                    entry = entries[oldest]
                    self.__logger(message = (f"Metric REST Evidence Capacity Eviction (unflushed evidence preserved)\n"
                                             f" * {oldest[0]}/{oldest[1]}/{oldest[2]}: results={entry['results']} events={entry['count']} "
                                             f"OI_received={entry['oiFirst']}..{entry['oiLast']} LS_received={entry['lsFirst']}..{entry['lsLast']} "
                                             f"last_data=[{entry['data']}] last_retry=[{entry['retry']}]"),
                                  logType = 'Diagnostic', color = 'light_yellow')
                entries.pop(oldest)
                evidence['dirty'].discard(oldest)
                evidence['evicted'] += 1
            entries[key] = {'count': 0, 'results': {}, 'data': '', 'retry': '',
                            'oiFirst': None, 'oiLast': None, 'lsFirst': None, 'lsLast': None}
        entry = entries[key]
        entry['count'] += 1
        entry['results'][result] = entry['results'].get(result, 0)+1
        entry['data' if result in ('complete', 'partial', 'empty', 'request_error') else 'retry'] = details
        for prefix, receivedAt in (('oi', oiReceivedAt), ('ls', lsReceivedAt)):
            if receivedAt is not None:
                first, last = prefix+'First', prefix+'Last'
                entry[first] = receivedAt if entry[first] is None else min(entry[first], receivedAt)
                entry[last] = receivedAt if entry[last] is None else max(entry[last], receivedAt)
        evidence['dirty'].add(key)

    def __flushMetricRESTEvidence(self, t_current):
        evidence = getattr(self, '_BinanceAPIManager__metricRESTEvidence', None)
        if evidence is None or t_current-evidence['lastFlush'] < 30:
            return
        evidence['lastFlush'] = t_current
        dirty = evidence['dirty']
        if not dirty:
            return
        lines = []
        for symbol, cause, bucket in sorted(dirty):
            entry = evidence['entries'][(symbol, cause, bucket)]
            details = entry['data']
            if isinstance(details, dict):
                details = ' '.join(f'{field}={value}' for field, value in details.items())
            lines.append(f" * {symbol}/{cause}/{bucket}: results={entry['results']} events={entry['count']} "
                         f"OI_received={entry['oiFirst']}..{entry['oiLast']} LS_received={entry['lsFirst']}..{entry['lsLast']} "
                         f"last_data=[{details}] last_retry=[{entry['retry']}]")
            entry['count'] = 0
            entry['results'].clear()
        message = (f"Metric REST Evidence Summary (30s; changed keys={len(dirty)}; capacity=256; evicted={evidence['evicted']}; receipt times=Unix seconds)\n"
                   + '\n'.join(lines))
        dirty.clear()
        evidence['evicted'] = 0
        self.__logger(message = message, logType = 'Diagnostic', color = 'light_yellow')

    def __getMetricRESTReadyAt(self, cause, pairStarted = False):
        state = getattr(self, '_BinanceAPIManager__metricRESTThrottle', None)
        if state is None:
            return 0
        if 'totalLimit' not in state:
            sharing = max(1, getattr(self, 'config_BinanceAPI', {}).get('rateLimitIPSharingNumber', 1))
            state['totalLimit'], state['dmLimit'] = int(900/sharing), int(450/sharing)
            if cause == 'dm' and not pairStarted and state['lastDM'] is not None and state['lastDM']+1 > time.monotonic():
                state['blocked'] = 'dm_pair_spacing'
        readyAt = 0
        if len(state['requests']) >= state['totalLimit']:
            readyAt = state['requests'][0]+300 if state['requests'] else float('inf')
        if cause == 'dm':
            if len(state['dmRequests']) >= state['dmLimit']:
                readyAt = max(readyAt, state['dmRequests'][0]+300 if state['dmRequests'] else float('inf'))
            if not pairStarted and state['lastDM'] is not None:
                readyAt = max(readyAt, state['lastDM']+1)
        return readyAt

    def __allowMetricRESTRequest(self, cause, pairStarted = False):
        state = getattr(self, '_BinanceAPIManager__metricRESTThrottle', None)
        if state is None:
            state = {'requests': deque(), 'dmRequests': deque(), 'lastDM': None, 'blocked': None}
            self.__metricRESTThrottle = state
        now = time.monotonic()
        for queue in (state['requests'], state['dmRequests']):
            while queue and queue[0] <= now-300:
                queue.popleft()
        config = getattr(self, 'config_BinanceAPI', {})
        sharing = config.get('rateLimitIPSharingNumber', 1)
        sharing = max(1, sharing)
        totalLimit, dmLimit = int(900/sharing), int(450/sharing)
        state['totalLimit'], state['dmLimit'] = totalLimit, dmLimit
        if len(state['requests']) >= totalLimit:
            state['blocked'] = 'rolling_300s_total'
            return False
        if cause == 'dm':
            if len(state['dmRequests']) >= dmLimit:
                state['blocked'] = 'rolling_300s_dm'
                return False
            if not pairStarted and state['lastDM'] is not None and now-state['lastDM'] < 1:
                state['blocked'] = 'dm_pair_spacing'
                return False
            if not pairStarted:
                state['lastDM'] = now
            state['dmRequests'].append(now)
        state['requests'].append(now)
        state['blocked'] = None
        return True

    def __flushRecentRecoveryDiagnostics(self, t_current):
        if not getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0):
            return
        if t_current-getattr(self, '_BinanceAPIManager__recentRecoveryLastDiagnostic', 0) < 30:
            return
        self.__recentRecoveryLastDiagnostic = t_current
        now = time.monotonic()
        lines = []
        recoveryCount = 0
        for symbol, requests in self.__binance_fetchRequests.items():
            for (target, cause), queue in requests.items():
                if cause != 'dm':
                    continue
                for position, request in enumerate(queue):
                    if not request.get('recentRecovery', False):
                        continue
                    recoveryCount += 1
                    tasks = request.get('_tasks') or ()
                    stages = {}
                    for task in tasks:
                        stage = task['status']
                        stages[stage] = stages.get(stage, 0)+1
                    selected = request.get('_lastSelectedAt')
                    lines.append(f" * {symbol}/{target} request={request['requestID']} queue_position={position} "
                                 f"wait_s={round(now-request['_queuedAt'], 3)} state={request['_status']} tasks={stages} "
                                 f"selections={request.get('_selections', 0)} "
                                 f"last_selected_ago_s={None if selected is None else round(now-selected, 3)}")
        dispatches = self.__fetchDispatches
        oldest = max((now-sent for _, sent in dispatches.values()), default=0)
        pause = self.__binance_fetchRequests_dmCausePause
        blocked = self.__binance_fetchBlock
        deadline = getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0)
        reasons = []
        if self.__binance_fetchRequests_ByStreamPoll: reasons.append('stream_poll_priority')
        if pause: reasons.append('dm_pause')
        if blocked: reasons.append('fetch_block')
        if t_current < deadline: reasons.append('retry_after')
        if self.__fetchDispatchRows >= 14400: reasons.append('ack_row_budget')
        throttle = getattr(self, '_BinanceAPIManager__metricRESTThrottle', None)
        if throttle is not None:
            for queue in (throttle['requests'], throttle['dmRequests']):
                while queue and queue[0] <= now-300:
                    queue.popleft()
            throttle['blocked'] = ('rolling_300s_total' if len(throttle['requests']) >= throttle['totalLimit'] else
                                   'rolling_300s_dm' if len(throttle['dmRequests']) >= throttle['dmLimit'] else
                                   'dm_pair_spacing' if throttle['lastDM'] is not None and now-throttle['lastDM'] < 1 else None)
        throttleSummary = None if throttle is None else {
            'blocked': throttle['blocked'], 'used_300s': len(throttle['requests']),
            'dm_used_300s': len(throttle['dmRequests']),
            'total_limit': throttle['totalLimit'], 'dm_limit': throttle['dmLimit']}
        if throttle is not None and throttle['blocked']: reasons.append(throttle['blocked'])
        self.__logger(message = (f"Recent Metric Recovery Queue Summary (30s) pending={recoveryCount} "
                                 f"current={self.__binance_fetchRequests_currentTarget} block_reasons={reasons} "
                                 f"first_open_pending={len(self.__binance_firstOpenTSSearchQueue)} "
                                 f"retry_deadline={deadline} dispatch_pending={len(dispatches)} "
                                 f"metric_throttle={throttleSummary} "
                                 f"dispatch_rows={self.__fetchDispatchRows} oldest_ack_wait_s={round(oldest, 3)}\n"
                                 + '\n'.join(lines)), logType = 'Diagnostic', color = 'light_yellow')

    def __applyMetricRetryAfter(self, responseHeaders, statusCode):
        if not hasattr(responseHeaders, 'items'):
            return
        retryAfter = next((value for key, value in responseHeaders.items()
                           if isinstance(key, str) and key.lower() == 'retry-after'), None)
        now = time.time()
        minimum = {418: 900, 429: 120}.get(statusCode)
        if retryAfter is None:
            if minimum is None:
                return
            retryAfter = minimum
        try:
            delay = float(retryAfter)
            if not 0 <= delay < _METRIC_VALUE_LIMIT:
                raise ValueError('invalid_retry_after')
            deadline = now+delay
            if not deadline < _METRIC_VALUE_LIMIT:
                raise ValueError('invalid_retry_after')
        except (TypeError, ValueError, OverflowError):
            try:
                retryDate = parsedate_to_datetime(retryAfter)
                if retryDate.tzinfo is None:
                    retryDate = retryDate.replace(tzinfo = timezone.utc)
                deadline = retryDate.timestamp()
            except (TypeError, ValueError, OverflowError, AttributeError):
                if minimum is None:
                    return
                deadline = now+minimum
        with _REST_COOLDOWN_LOCK:
            self.__binance_fetchRetryAfter = max(getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0), now, deadline)
        _diagnostic('api_cooldown_ms', max(0, self.__binance_fetchRetryAfter-now)*1000, stage = 'rest')

    def __summarizeHistoricalMetricExtras(self, symbol, cause, timestamps, requestedRanges, missingFields = None):
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp
        ranges = [(func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = beg, mrktReg = None, nTicks = 0), end)
                  for beg, end in requestedRanges]
        if not ranges:
            return set()
        range_beg = min(beg for beg, end in ranges)
        range_end = max(end for beg, end in ranges)
        now = time.time()
        extras = {timestamp for timestamp in timestamps
                  if type(timestamp) is int and 0 <= timestamp <= now
                  and timestamp % KLINTERVAL_METRICS_S == 0
                  and not any(beg <= timestamp <= end for beg, end in ranges)}
        if extras and missingFields is not None:
            groups = {}
            for timestamp in extras:
                key = (timestamp // 86400, missingFields[timestamp])
                summary = groups.get(key)
                if summary is None:
                    groups[key] = [1, timestamp, timestamp]
                else:
                    summary[0] += 1
                    summary[1] = min(summary[1], timestamp)
                    summary[2] = max(summary[2], timestamp)
            for (utcDay, fields), (count, earliest, latest) in sorted(groups.items()):
                utcDate = datetime.fromtimestamp(utcDay*86400, timezone.utc).strftime('%Y-%m-%d')
                self.__logger(message = (f"Historical Metric Extras With Missing Fields Outside Requested Ranges Were Disposed. "
                                         f"Symbol: {symbol}, Cause: {cause}, UTC Date: {utcDate}, "
                                         f"Missing Fields: {','.join(fields)}, Count: {count}, "
                                         f"Earliest Epoch: {earliest}, Latest Epoch: {latest}"),
                              logType = 'Warning', color = 'light_magenta')
        elif extras:
            before = sum(timestamp < range_beg for timestamp in extras)
            after = sum(timestamp > range_end for timestamp in extras)
            self.__logger(message = (f"Historical Metric Extras Outside Requested Ranges Were Disposed.\n"
                                     f" * Symbol: {symbol}\n * Cause: {cause}\n"
                                     f" * Count: {len(extras)} (before={before}, between={len(extras)-before-after}, after={after})\n"
                                     f" * Timestamp Range: {min(extras)}..{max(extras)}"),
                          logType = 'Diagnostic', color = 'light_yellow')
        return extras

    def __handleFetchTask_REST_depth(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Instances
        task_status = fetchTask['status']
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp

        #[2]: pending -> Fetch Depth Snapshot From REST
        if task_status == 'pending':
            #[2-1]: Fetch Block Check
            if self.__binance_fetchBlock or self.__marketRESTBlocked(symbol):
                return
            
            #[2-2]: API Rate Limit Check
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 20, extraOnly = True, apply = True, printUpdated = True):
                return
        
            #[2-3]: Fetch Attempt & Save Data
            try: 
                ob_fetched = self.__callREST(self.__binance_client_default.futures_order_book, _stage = 'futures_order_book', _market = True, symbol = symbol, limit = 1000)
                fetchTask['data'] = ob_fetched
            except Exception as e:
                self.__applyRESTError(e, symbol)
                self.__logger(message = (f"An Unexpected Error Ocurred While Attempting To Fetch Depth Snapshot.\n"
                                        f" * Symbol:         {symbol}\n"
                                        f" * Cause:          {cause}\n"
                                        f" * Error:          {e}\n"
                                        f" * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                            logType = 'Warning', 
                            color   = 'light_red')
                return
            
            #[2-4]: Status Update
            fetchTask['status'] = 'fetched'

        #[3]: fetched -> Process Fetched Data
        if task_status == 'fetched':
            #[3-1]: Instances
            sd_symbol         = self.__binance_TWM_StreamingData[symbol]
            sd_depths         = sd_symbol['depths']
            sd_quotePrecision = sd_symbol['quotePrecision']
            sd_pricePrecision = sd_symbol['pricePrecision']
            sd_depths_depths  = sd_depths['depths']
            sd_depths_buffer  = sd_depths['buffer']
            ob_fetched        = fetchTask['data']

            #[3-2]: Buffer Check
            if not sd_depths_buffer:
                return

            #[3-3]: Buffer Filtering
            ob_fetched_lastUID           = ob_fetched.get('lastUpdateId')
            if (type(ob_fetched_lastUID) is not int or ob_fetched_lastUID < 0
                    or 'bids' not in ob_fetched or 'asks' not in ob_fetched):
                fetchTask['status'], fetchTask['data'] = 'pending', None
                self.__logger(message = f"Invalid Depth Snapshot. Fetch Will Be Retried. Symbol: {symbol}", logType = 'Warning', color = 'light_magenta')
                return
            sd_depths_buffer_valid       = deque()
            sd_depths_buffer_lastUID     = None
            sd_depths_buffer_abnormality = None
            #---[3-3-1]: Valid Contents Check
            for depth_base in sd_depths_buffer:
                #[3-3-1-1]: Unpack Base Data
                (db_intervalTS, 
                 db_firstUID, 
                 db_finalUID, 
                 db_finalUID_lastStream, 
                 db_bids, 
                 db_asks) = depth_base
                
                #[3-3-1-2]: Discard Any Contents That Are Older Than The Snapshot
                if db_finalUID < ob_fetched_lastUID:
                    continue 

                #[3-3-1-3]: The First Content (Check Skip)
                if sd_depths_buffer_lastUID is None:
                    if ob_fetched_lastUID < db_firstUID:
                        sd_depths_buffer_abnormality = 'Skip'
                        break

                #[3-3-1-4]: The Contents Afterwards Must Satisfy Continuity
                elif db_finalUID_lastStream != sd_depths_buffer_lastUID:
                    sd_depths_buffer_abnormality = 'Discontinuity'
                    break

                #[3-3-1-5]: Valid Buffer & Last Final UID Update
                sd_depths_buffer_valid.append(depth_base)
                sd_depths_buffer_lastUID = db_finalUID

            #---[3-3-2]: Empty Valid Buffer Handling
            if not sd_depths_buffer_valid and sd_depths_buffer_abnormality is None:
                return

            #---[3-3-3]: Buffer Abnormality Handling
            if sd_depths_buffer_abnormality is not None:
                #[3-3-3-1]: If Discontinuity, Clear The Buffer
                if sd_depths_buffer_abnormality == 'Discontinuity':
                    sd_depths_buffer.clear()
                #[3-3-3-2]: Go Back To 'pending' Status To Fetch Again
                fetchTask['status'] = 'pending'
                fetchTask['data']   = None
                #[3-3-3-3]: Log and Exit
                self.__logger(message = (f"Buffer {sd_depths_buffer_abnormality} Detected While Processing A Depth Snapshot Fetch. It Will Be Re-Tried Once Buffer Is Filled.\n"
                                        f" * Symbol: {symbol}"
                                        ),
                            logType = 'Update',
                            color   = 'light_magenta')
                return
            
            #[3-4]: Handle Previous Interval & Gap Filling
            intervalTS   = sd_depths_buffer_valid[0][0]
            sd_depths['recoveryUntilTS'] = func_gnitt(intervalID = KLINTERVAL, timestamp = intervalTS, mrktReg = None, nTicks = 1)
            lastInterval = sd_depths['lastInterval']
            if lastInterval is not None:
                li_openTS = lastInterval[DEPTHINDEX_OPENTIME]
                if li_openTS <= intervalTS:
                    #[3-4-1]: Record The Last Interval As Closed And Save To The Announcement Buffer
                    if not lastInterval[DEPTHINDEX_CLOSED]:
                        lastInterval[DEPTHINDEX_CLOSED] = True
                        lastInterval[DEPTHINDEX_SOURCE] = FORMATTEDDATATYPE_INCOMPLETE
                        sd_depths_depths[li_openTS] = tuple(lastInterval)

                    #[3-4-2]: Fill In Any Gaps With Dummy Depths Interval Data
                    di_openTS = func_gnitt(intervalID = KLINTERVAL, timestamp = li_openTS, mrktReg = None, nTicks = 1)
                    while di_openTS < intervalTS:
                        di_openTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = di_openTS, mrktReg = None, nTicks = 1)
                        dummyInterval = (di_openTS,             #[0]:  openTS
                                        di_openTS_next-1,       #[1]:  closeTS
                                        None,                   #[2]:  bids5
                                        None,                   #[3]:  bids4
                                        None,                   #[4]:  bids3
                                        None,                   #[5]:  bids2
                                        None,                   #[6]:  bids1
                                        None,                   #[7]:  bids0
                                        None,                   #[8]:  asks0
                                        None,                   #[9]:  asks1
                                        None,                   #[10]: asks2
                                        None,                   #[11]: asks3
                                        None,                   #[12]: asks4
                                        None,                   #[13]: asks5
                                        True,                   #[14]: closed
                                        FORMATTEDDATATYPE_DUMMY #[15]: depthType
                                        )
                        sd_depths_depths[di_openTS] = dummyInterval
                        di_openTS = di_openTS_next
            sd_depths['lastInterval'] = None

            #[3-5]: Depth Map Update
            dMap_bids = sd_depths['dMap_bids']
            dMap_asks = sd_depths['dMap_asks']
            dMap_bids.clear()
            dMap_asks.clear()
            func_normalizePrice = self.__normalizeDepthPrice
            for pl_str, qt_str in ob_fetched['bids']:
                dMap_bids[func_normalizePrice(pl_str)] = float(qt_str)
            for pl_str, qt_str in ob_fetched['asks']:
                dMap_asks[func_normalizePrice(pl_str)] = float(qt_str)
            dMap_bids_plMax = max((float(pl_str) for pl_str in dMap_bids), default = None)
            dMap_asks_plMin = min((float(pl_str) for pl_str in dMap_asks), default = None)
            sd_depths['dMap_bids_plMax'] = dMap_bids_plMax
            sd_depths['dMap_asks_plMin'] = dMap_asks_plMin

            #[3-6]: Buffer Update
            sd_depths['buffer'] = sd_depths_buffer_valid

            #[3-7]: Task Status Update
            fetchTask['status'] = 'complete'

    def __handleFetchTask_REST_aggTrade(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Instances
        task_status = fetchTask['status']
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp

        #[2]: pending -> Fetch AggTrades From REST
        if task_status == 'pending':
            if time.time() < fetchTask.get('retryAfter', 0):
                return
            if 'fetchTargetOriginal' not in fetchTask and fetchTask['fetchTarget'] is not None:
                original_type, original_range = fetchTask['fetchTarget']
                fetchTask['fetchTargetOriginal'] = (original_type, list(original_range))
            #[2-1]: Fetch Block Check
            if self.__binance_fetchBlock or self.__marketRESTBlocked(symbol):
                return
            
            #[2-2]: API Rate Limit Check
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 20, extraOnly = True, apply = True, printUpdated = True):
                return
        
            #[2-3]: Fetch Attempt & Save Data
            try: 
                ft_type, ft_range = fetchTask['fetchTarget']

                #[2-3-1]: Fetching With Timestamp Begin & AggTID End Range
                if ft_type == 'timestampBeg_aggTIDEnd':
                    #[2-3-1-1]: Fetch & Data Save
                    ts_beg_ms = ft_range[0]*1000
                    ts_end_ms = func_gnitt(intervalID = auxiliaries.KLINE_INTERVAL_ID_1h, timestamp = ts_beg_ms, mrktReg = None, nTicks = 1)*1000-1
                    ats_fetched = self.__callREST(self.__binance_client_default.futures_aggregate_trades, _stage = 'futures_aggregate_trades', _market = True, symbol    = symbol,
                                                                                         startTime = ts_beg_ms,
                                                                                         endTime   = ts_end_ms,
                                                                                         limit     = 1000)
                    #[2-3-1-2]: Timestamp Filtering & Data Save
                    aggTID_end = ft_range[1]
                    for at_f_idx, at_f in enumerate(ats_fetched):
                        if at_f['a'] < aggTID_end:
                            continue
                        else:
                            if   at_f['a'] == aggTID_end: ats_fetched = ats_fetched[:at_f_idx+1]
                            elif aggTID_end < at_f['a']:  ats_fetched = ats_fetched[:at_f_idx]
                            break
                    fetchTask['data'].extend(ats_fetched)
                    #[2-3-3-3]: Fetch Continuation Check
                    if 1000 <= len(ats_fetched) and ats_fetched[-1]['a'] < aggTID_end:
                        fetchTask['fetchTarget'] = ('aggTID', [ats_fetched[-1]['a']+1, aggTID_end])
                        return
                    #[2-3-1-4]: Status Update (Fetch Complete)
                    fetchTask['status'] = 'fetched'
                    
                #[2-3-3]: Fetching With AggTID Range
                elif ft_type == 'aggTID':
                    #[2-3-3-1]: Fetch & Data Save
                    nExpected = ft_range[1]-ft_range[0]+1
                    ats_fetched = self.__callREST(self.__binance_client_default.futures_aggregate_trades, _stage = 'futures_aggregate_trades', _market = True, symbol = symbol,
                                                                                         fromId = ft_range[0],
                                                                                         limit  = min(nExpected, 1000))
                    fetchTask['data'].extend(ats_fetched[:nExpected])
                    #[2-3-3-2]: Fetch Continuation Check
                    if 1000 < nExpected:
                        ft_range_beg_new_expected = ft_range[0]+1000
                        ft_range_beg_new_actual   = ats_fetched[-1]['a']+1 if ats_fetched else 0
                        ft_range[0] = max(ft_range_beg_new_expected, ft_range_beg_new_actual)
                        if ft_range[0] <= ft_range[1]:
                            return
                    #[2-3-3-3]: Status Update (Fetch Complete)
                    fetchTask['status'] = 'fetched'

            except Exception as e:
                self.__applyRESTError(e, symbol)
                self.__logger(message = (f"An Unexpected Error Ocurred While Attempting To Fetch AggTrades.\n"
                                        f" * Symbol:         {symbol}\n"
                                        f" * Cause:          {cause}\n"
                                        f" * Error:          {e}\n"
                                        f" * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                            logType = 'Warning', 
                            color   = 'light_red')
                return

        #[3]: fetched -> Process Fetched Data
        if task_status == 'fetched':
            #[3-1]: Instances
            sd_symbol           = self.__binance_TWM_StreamingData[symbol]
            sd_aggTrades        = sd_symbol['aggTrades']
            sd_aggTrades_buffer = sd_aggTrades['buffer']
            aggTrades_fetched   = fetchTask['data']

            #[3-2]: Formatt The Fetched AggTrades For Buffer Insertion
            invalidTrade = False
            try:
                ats_f_formatted = [(aggregateID, float(at_f['p']), float(at_f['q']), at_f['m'],
                                   lastID-firstID+1, float(at_f['T']/1000))
                                  if type(aggregateID := at_f['a']) is type(firstID := at_f['f']) is type(lastID := at_f['l']) is int
                                  and 0 <= aggregateID and 0 <= firstID <= lastID else self.__rejectInvalidTradeIDRange()
                                  for at_f in aggTrades_fetched]
            except (KeyError, TypeError, ValueError, OverflowError):
                invalidTrade = True
            if invalidTrade:
                ids = [at_f['a'] for at_f in aggTrades_fetched if type(at_f.get('a')) is int and 0 <= at_f['a']]
                original = fetchTask.get('fetchTargetOriginal')
                if original is not None:
                    fetchTask['fetchTarget'] = (original[0], list(original[1]))
                elif fetchTask['fetchTarget'] is None and ids:
                    fetchTask['fetchTarget'] = ('aggTID', [min(ids), max(ids)])
                fetchTask['status'], fetchTask['data'] = 'pending', []
                attempts = min(fetchTask.get('retryAttempts', 0)+1, 5)
                fetchTask['retryAttempts'], fetchTask['retryAfter'] = attempts, time.time()+min(5*2**(attempts-1), 60)
                _diagnostic('api_retries', stage = 'aggTrade', reason = 'invalid_trade_range')
                self.__logger(message = f"Invalid AggTrade Fields Or ID Range. Fetch Will Be Retried. Symbol: {symbol}", logType = 'Warning', color = 'light_magenta')
                return

            #[3-3]: Insert The Fetched AggTrades Into The Buffer
            if ats_f_formatted:
                idx_insertion    = len(sd_aggTrades_buffer)
                at_fs_lastAggTID = aggTrades_fetched[-1]['a']
                for at_b_idx, at_b in enumerate(sd_aggTrades_buffer):
                    if at_fs_lastAggTID < at_b[0]:
                        idx_insertion = at_b_idx
                        break
                sd_aggTrades_buffer[idx_insertion:idx_insertion] = ats_f_formatted

            #[3-4]: Task Status Update
            fetchTask['status'] = 'complete'

    def __releaseCachedMetricOI(self, symbol, rows):
        # A Failed LS Request Must Not Hide OI Already Received For The Same Bucket.
        state = self.__binance_TWM_StreamingData.get(symbol, {}).get('metrics')
        if state is None:
            return
        retained = dict(state.get('pendingIntervals', {}))
        active = state['lastInterval']
        if active is not None:
            retained[active[0]] = tuple(active)
        values = {}
        for row in rows:
            timestamp = row.get('timestamp')
            if type(timestamp) is not int or timestamp < 0 or timestamp % (KLINTERVAL_METRICS_S*1000):
                continue
            fields = values.setdefault(timestamp//1000, [None, None])
            for index, field in enumerate(('sumOpenInterest', 'sumOpenInterestValue')):
                if fields[index] is None:
                    fields[index] = self.__metricValue(row.get(field))
        for timestamp, previous in retained.items():
            bucket = timestamp//KLINTERVAL_METRICS_S*KLINTERVAL_METRICS_S
            fields = values.get(bucket)
            if fields is None or all(value is None for value in fields):
                continue
            _, _, updated = self.__processInternalStreamMessages_Metric(
                streamData = {'e': 'metric', 'E': timestamp, 'a': previous[1], 's': symbol,
                              'o': fields[0], 'v': fields[1], 'r': None, 'x': previous[5]},
                ignoreFetchWaitCheck = True)
            if updated:
                self.__binance_TWM_StreamingData[symbol]['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['metric']

    def __handleFetchTask_REST_metric(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Instances
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp
        recordEvidence = cause in ('poll', 'stream')

        #[2]: pending -> Fetch Metric Data From REST
        if fetchTask['status'] == 'pending':
            #[2-1]: Fetch Block Check
            if self.__binance_fetchBlock or self.__marketRESTBlocked(symbol) or self.__getMetricRESTReadyAt(cause) > time.monotonic():
                return

            #[2-2]: Effective Fetch Target Range (REST Limit: 500 Intervals Per Call)
            ftr = fetchTask['fetchTarget']
            ftr_beg_5m  = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = ftr[0],     mrktReg = None, nTicks = 0)
            ftr_end_5m  = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = ftr[1],     mrktReg = None, nTicks = 1)  -1
            ftr_end_max = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = ftr_beg_5m, mrktReg = None, nTicks = 500)-1
            ftr_eff       = (ftr_beg_5m, min(ftr_end_5m, ftr_end_max))
            ftr_processed = (ftr[0], min(ftr[1], ftr_eff[1]))

            #[2-3]: API Rate Limit Check (Weight 0 For These Endpoints, But Still Tracked For Consistency)
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, 
                                            weight    = 0,
                                            extraOnly = True,
                                            apply     = True):
                self.__binance_fetchBlock = True
                return

            #[2-4]: Fetch Attempt & Save Data
            if not self.__allowMetricRESTRequest(cause):
                return
            if recordEvidence:
                attemptedAt = time.time()
                previousAttemptAt = fetchTask.get('metricAttemptAt')
                fetchTask['metricAttemptAt'] = attemptedAt
                fetchTask['metricAttempts'] = fetchTask.get('metricAttempts', 0)+1
                fetchTask['metricAttemptDelay'] = None if previousAttemptAt is None else round(attemptedAt-previousAttemptAt, 3)
                fetchTask['metricOICached'] = fetchTask.get('metricOI') is not None
            try:
                oi_fetched = fetchTask.get('metricOI')
                pairStarted = False
                if oi_fetched is None:
                    pairStarted = True
                    oi_fetched = self.__callREST(self.__binance_client_default.futures_open_interest_hist, _stage = 'futures_open_interest_hist', _market = True, symbol    = symbol,
                                                                                          period    = KLINTERVAL_METRICS_CLIENT,
                                                                                          startTime = ftr_eff[0]*1000,
                                                                                          endTime   = ftr_eff[1]*1000,
                                                                                          limit     = 500)
                    fetchTask['metricOI'] = oi_fetched
                    if recordEvidence:
                        fetchTask['metricOIReceivedAt'] = time.time()
                if pairStarted and not self.__allowMetricRESTRequest(cause, pairStarted = True):
                    return
                ls_fetched = self.__callREST(self.__binance_client_default.futures_global_longshort_ratio, _stage = 'futures_global_longshort_ratio', _market = True, symbol    = symbol,
                                                                                          period    = KLINTERVAL_METRICS_CLIENT,
                                                                                          startTime = ftr_eff[0]*1000,
                                                                                          endTime   = ftr_eff[1]*1000,
                                                                                          limit     = 500)
                if recordEvidence:
                    fetchTask['metricLSReceivedAt'] = time.time()
                fetchTask['data'] = (ftr_processed, ftr_eff, oi_fetched, ls_fetched)
                fetchTask.pop('metricOI', None)
            except Exception as e:
                self.__applyRESTError(e, symbol)
                failedEndpoint = 'openInterestHist' if fetchTask.get('metricOI') is None else 'globalLongShortAccountRatio'
                errorResponse  = getattr(e, 'response', None)
                responseHeaders = getattr(errorResponse, 'headers', None) if errorResponse is not None else None
                responseHeaders = responseHeaders if responseHeaders is not None else {}
                statusCode = getattr(e, 'status_code', None)
                if statusCode is None and errorResponse is not None:
                    statusCode = getattr(errorResponse, 'status_code', None)
                self.__applyMetricRetryAfter(responseHeaders, statusCode)
                if cause in ('poll', 'stream') and fetchTask.get('metricOI'):
                    self.__releaseCachedMetricOI(symbol, fetchTask['metricOI'])
                if recordEvidence:
                    oiRows = fetchTask.get('metricOI') or []
                    oiBucketReceived = any(type(row.get('timestamp')) is int and row['timestamp']//1000 == ftr_eff[0]
                                           and (self.__metricValue(row.get('sumOpenInterest')) is not None
                                                or self.__metricValue(row.get('sumOpenInterestValue')) is not None) for row in oiRows)
                    self.__recordMetricRESTEvidence(symbol, cause, ftr_eff[0], 'request_error',
                                                    {'endpoint': failedEndpoint, 'status': statusCode, 'range': ftr_eff,
                                                     'request_attempt': fetchTask['metricAttempts'], 'actual_delay': fetchTask['metricAttemptDelay'],
                                                     'retry_deadline': getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0),
                                                     'OI_rows': len(oiRows), 'OI_cached': fetchTask.get('metricOICached', False), 'LS_received': False,
                                                     'OI_response_at': fetchTask.get('metricOIReceivedAt')},
                                                    oiReceivedAt = fetchTask.get('metricOIReceivedAt') if oiBucketReceived else None)
                self.__logger(message = (f"An Unexpected Error Ocurred While Attempting To Fetch Metric Data.\n"
                                         f" * Symbol:         {symbol}\n"
                                         f" * Cause:          {cause}\n"
                                         f" * Endpoint:       {failedEndpoint}\n"
                                         f" * Start Time Ms:  {ftr_eff[0]*1000}\n"
                                         f" * End Time Ms:    {ftr_eff[1]*1000}\n"
                                         f" * HTTP Status:    {statusCode}\n"
                                         f" * Retry-After:    {responseHeaders.get('Retry-After')}\n"
                                         f" * Retry Deadline: {getattr(self, '_BinanceAPIManager__binance_fetchRetryAfter', 0)}\n"
                                         f" * Used Weight 1m: {responseHeaders.get('X-MBX-USED-WEIGHT-1M')}\n"
                                         f" * Server Date:    {responseHeaders.get('Date')}\n"
                                         f" * Error:          {e}\n"
                                         f" * Detailed Trace: {traceback.format_exc()}"
                                        ), 
                              logType = 'Warning', 
                              color   = 'light_red')
                return

            #[2-5]: Fetch Target Update
            if not (ftr[0] == ftr_processed[0] and ftr[1] == ftr_processed[1]): fetchTask['fetchTarget'] = (ftr_processed[1]+1, ftr[1])
            else:                                                               fetchTask['fetchTarget'] = None

            #[2-6]: Status Update
            fetchTask['status'] = 'fetched'

        #[3]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[3-1]: Instances
            processedRange_1m, fetchedRange_5m, oi_fetched, ls_fetched = fetchTask['data']
            func_gnitt = auxiliaries.getNextIntervalTickTimestamp

            #[3-2]: Expected Fetched Metric Timestamps
            emts_expected = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                 mrktReg           = None, 
                                                                 timestamp_beg     = processedRange_1m[0], 
                                                                 timestamp_end     = processedRange_1m[1], 
                                                                 lastTickInclusive = True)

            #[3-3]: Merge The Two REST Responses By Timestamp
            oi_5m_dict, ls_5m_dict = {}, {}
            func_metricValue = self.__metricValue
            for rows, result, fields in ((oi_fetched, oi_5m_dict, ('sumOpenInterest', 'sumOpenInterestValue')),
                                         (ls_fetched, ls_5m_dict, ('longShortRatio',))):
                for row in rows:
                    timestamp = row.get('timestamp')
                    if type(timestamp) is not int or timestamp < 0:
                        continue
                    values = result.setdefault(timestamp//1000, {})
                    for field in fields:
                        if values.get(field) is None:
                            values[field] = func_metricValue(row.get(field))

            #[3-4]: Format Metrics
            emts_5m_filled    = set()
            metrics_formatted = []
            isNotPoll = (cause != 'poll')
            emt_5m_previous = None
            emt_5m_next = None
            for emt in emts_expected:
                if emt_5m_previous is None or not emt_5m_previous <= emt < emt_5m_next:
                    emt_5m = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = emt, mrktReg = None, nTicks = 0)
                else:
                    emt_5m = emt_5m_previous
                #[3-4-1]: Preserve Each Independently Available Metric Field
                if emt_5m != emt_5m_previous:
                    emts_5m_filled.add(emt_5m)
                    emt_5m_next = emt_5m+KLINTERVAL_METRICS_S
                    oi_5m_raw = oi_5m_dict.get(emt_5m) or {}
                    ls_5m_raw = ls_5m_dict.get(emt_5m) or {}
                    values = (oi_5m_raw.get('sumOpenInterest'), oi_5m_raw.get('sumOpenInterestValue'), ls_5m_raw.get('longShortRatio'))
                    complete = values[0] is not None and values[1] is not None and values[2] is not None
                    if not complete:
                        _diagnostic('market_data_missing', symbol = symbol, stage = 'metric', reason = 'partial' if any(value is not None for value in values) else 'unpublished')
                    source = FORMATTEDDATATYPE_FETCHED if complete else FORMATTEDDATATYPE_INCOMPLETE
                    if recordEvidence:
                        pollingRetry = getattr(self, '_BinanceAPIManager__binance_TWM_StreamingData', {}).get(symbol, {}).get('metrics', {}).get('pollingRetry')
                        pollAttempt = pollingRetry[1]+1 if pollingRetry is not None and pollingRetry[0] == emt_5m else 1
                        result = 'complete' if complete else 'partial' if any(value is not None for value in values) else 'empty'
                        self.__recordMetricRESTEvidence(symbol, cause, emt_5m, result,
                                                        {'OI_fields': (values[0] is not None, values[1] is not None), 'LS_field': values[2] is not None,
                                                         'OI_row': emt_5m in oi_5m_dict, 'LS_row': emt_5m in ls_5m_dict,
                                                         'OI_rows': len(oi_fetched), 'LS_rows': len(ls_fetched), 'OI_cached': fetchTask.get('metricOICached', False),
                                                         'OI_response_at': fetchTask.get('metricOIReceivedAt'), 'LS_response_at': fetchTask.get('metricLSReceivedAt'),
                                                         'request_attempt': fetchTask.get('metricAttempts', 1), 'poll_attempt': pollAttempt,
                                                         'actual_delay': fetchTask.get('metricAttemptDelay')},
                                                        oiReceivedAt = fetchTask.get('metricOIReceivedAt') if values[0] is not None or values[1] is not None else None,
                                                        lsReceivedAt = fetchTask.get('metricLSReceivedAt') if values[2] is not None else None)
                    emt_5m_previous = emt_5m
                if not complete:
                    if cause in ('stream', 'dm'):
                        self.__logger(message = (f"An Expected Metric Was Partially Or Not Fetched. Available Fields Will Be Preserved For Recovery.\n"
                                                 f" * Symbol:    {symbol}\n"
                                                 f" * Cause:     {cause}\n"
                                                 f" * Timestamp: {emt}"
                                                ),
                                      logType = 'Warning',
                                      color   = 'light_magenta')
                #[3-4-2]: Reformat And Save
                m_formatted = (emt,
                               func_gnitt(intervalID = KLINTERVAL, 
                                          timestamp  = emt, 
                                          mrktReg    = None, 
                                          nTicks     = 1)-1,
                               *values,
                               isNotPoll,
                               source)
                metrics_formatted.append(m_formatted)

            #[3-5]: Unexpected Metrics
            tss_ue = (set(oi_5m_dict) | set(ls_5m_dict))-emts_5m_filled
            if tss_ue:
                normalExtras = {timestamp for timestamp in tss_ue
                                if timestamp in oi_5m_dict and timestamp in ls_5m_dict
                                and oi_5m_dict[timestamp].get('sumOpenInterest') is not None
                                and oi_5m_dict[timestamp].get('sumOpenInterestValue') is not None
                                and ls_5m_dict[timestamp].get('longShortRatio') is not None}
                tss_ue -= self.__summarizeHistoricalMetricExtras(symbol, cause, normalExtras, (fetchedRange_5m,))
            for ts_ue in tss_ue:
                oi_ue = oi_5m_dict.get(ts_ue, None)
                ls_ue = ls_5m_dict.get(ts_ue, None)
                self.__logger(message = (f"Unexpected Metric Detected. It Will Be Disposed, But An User Attention Is Advised\n"
                                         f" * Symbol:           {symbol}\n"
                                         f" * Cause:            {cause}\n"
                                         f" * Timestamp:        {ts_ue}\n"
                                         f" * Open Interest:    {oi_ue}\n"
                                         f" * Long Short Ratio: {ls_ue}"
                                        ), 
                                logType = 'Warning',
                                color   = 'light_magenta')

            #[3-6]: Formatted Data Save
            fetchTask['data']   = metrics_formatted
            fetchTask['status'] = 'formatted'
            if recordEvidence:
                for key in ('metricAttempts', 'metricAttemptAt', 'metricAttemptDelay', 'metricOIReceivedAt', 'metricLSReceivedAt', 'metricOICached'):
                    fetchTask.pop(key, None)

        #[4]: formatted -> Dispatch Data
        if fetchTask['status'] == 'formatted':
            #[4-1]: Formatted Data
            metrics_formatted = fetchTask['data']

            #[4-2]: Stream Cause
            if cause == 'stream':
                #[4-2-1]: Buffer Insertion Position Search
                sd_metrics_buffer = self.__binance_TWM_StreamingData[symbol]['metrics']['buffer']
                idx_insertion     = len(sd_metrics_buffer)
                m_fs_lastOpenTS   = metrics_formatted[-1][METRICINDEX_OPENTIME]
                for m_b_idx, m_b in enumerate(sd_metrics_buffer):
                    if m_fs_lastOpenTS < m_b[0]:
                        idx_insertion = m_b_idx
                        break
                #[4-2-2]: Buffer Insertion
                sd_metrics_buffer[idx_insertion:idx_insertion] = metrics_formatted

            #[4-3]: Poll Cause
            elif cause == 'poll':
                retryBuckets = set()
                for metric in metrics_formatted:
                    #[4-3-1]: Data Formatting
                    sd = {'e': 'metric',                              # Event type
                          'E': metric[METRICINDEX_OPENTIME],          # Open Time
                          'a': metric[METRICINDEX_CLOSETIME],         # Close Time
                          's': symbol,                                # Symbol
                          'o': metric[METRICINDEX_OPENINTEREST],      # Open Interest
                          'v': metric[METRICINDEX_OPENINTERESTVALUE], # Open Interest Value
                          'r': metric[METRICINDEX_LONGSHORTRATIO],    # Long Short Ratio
                          'x': metric[METRICINDEX_CLOSED]}            # Is This Metric Closed?
                    #[4-3-2]: Process Attempt
                    bucket = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = metric[0], mrktReg = None, nTicks = 0)
                    _symbol, _dType, _raiseUFlag = self.__processInternalStreamMessages_Metric(
                        streamData = sd, ignoreFetchWaitCheck = True, updatePollingRetry = bucket not in retryBuckets)
                    retryBuckets.add(bucket)
                    #[4-3-3]: Update Flag Raise
                    if _raiseUFlag:
                        self.__binance_TWM_StreamingData[_symbol]['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['metric']

                state = self.__binance_TWM_StreamingData[symbol]['metrics']
                active = state['lastInterval']
                retained = dict(state.get('pendingIntervals', {}))
                if active is not None:
                    retained[active[0]] = tuple(active)
                for metric in metrics_formatted:
                    bucket = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = metric[0], mrktReg = None, nTicks = 0)
                    for timestamp, previous in retained.items():
                        if metric[0] < timestamp < bucket+KLINTERVAL_METRICS_S:
                            _, _, updated = self.__processInternalStreamMessages_Metric(
                                streamData = {'e': 'metric', 'E': timestamp, 'a': previous[1], 's': symbol,
                                              'o': metric[2], 'v': metric[3], 'r': metric[4], 'x': previous[5]},
                                ignoreFetchWaitCheck = True)
                            if updated:
                                self.__binance_TWM_StreamingData[symbol]['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['metric']

            #[4-4]: DM Cause
            elif cause == 'dm':
                if not self.__dispatchHistoryData(fetchTask, 'metric', requestID,
                                                  fetchTask['fetchTarget'] is None and isLastCompletion, False):
                    return

            #[4-5]: Fetch Continuation | Fetch Task Completion Check
            if fetchTask['fetchTarget'] is not None: fetchTask['status'] = 'pending'
            else:                                    fetchTask['status'] = 'complete'

    def __handleFetchTask_VISION_kline(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Process 'pending' & 'waitingResult' cases. If not in these cases, True will be returned
        isNextStep = self.__handleFetchTask_VISION_DBVF(fetchTask = fetchTask)
        if not isNextStep:
            return
        
        #[2]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[2-1]: Instances
            sd_symbol        = self.__binance_TWM_StreamingData[symbol]
            sd_klines        = sd_symbol['klines']
            sd_klines_buffer = sd_klines['buffer']
            fetchedRanges    = fetchTask['fetchTarget'][1]
            fetchedKlines    = fetchTask['data']
            func_gnitt       = auxiliaries.getNextIntervalTickTimestamp

            #[2-2]: Preprocess Depths
            #---[2-2-1]: Fetched From Vision (In Bytes)
            if isinstance(fetchedKlines, bytes):
                #[2-2-1-1]: Zip File Read
                with zipfile.ZipFile(io.BytesIO(fetchedKlines)) as z:
                    fetchedKlines = polars.read_csv(source       = z.read(z.namelist()[0]),
                                                    has_header   = False, 
                                                    infer_schema = False)

                #[2-2-1-2]: Header Check & Filtering
                if not fetchedKlines.is_empty() and not fetchedKlines[0, "column_1"].isdigit():
                    fetchedKlines = fetchedKlines[1:]

                #[2-2-1-3]: Aggregation
                fetchedKlines = fetchedKlines.with_columns([(polars.col("column_1").cast(polars.Int64) // 1000).alias("t_open"),
                                                             polars.col("column_2").cast(polars.Float64).alias("p_open"),
                                                             polars.col("column_3").cast(polars.Float64).alias("p_high"),
                                                             polars.col("column_4").cast(polars.Float64).alias("p_low"),
                                                             polars.col("column_5").cast(polars.Float64).alias("p_close"),
                                                             polars.col("column_6").cast(polars.Float64).alias("baseAssetVolume"),
                                                             (polars.col("column_7").cast(polars.Int64) // 1000).alias("t_close"),
                                                             polars.col("column_8").cast(polars.Float64).alias("quoteAssetVolume"),
                                                             polars.col("column_9").cast(polars.Int64).alias("nTrades"),
                                                             polars.col("column_10").cast(polars.Float64).alias("baseAssetVolume_takerBuy"),
                                                             polars.col("column_11").cast(polars.Float64).alias("quoteAssetVolume_takerBuy"),
                                                           ])
                fetchedKlines_dict = {row["t_open"]: [row["t_open"], 
                                                      row["p_open"], 
                                                      row["p_high"], 
                                                      row["p_low"], 
                                                      row["p_close"], 
                                                      row["baseAssetVolume"],
                                                      row["t_close"], 
                                                      row["quoteAssetVolume"], 
                                                      row["nTrades"], 
                                                      row["baseAssetVolume_takerBuy"], 
                                                      row["quoteAssetVolume_takerBuy"]
                                                     ] for row in fetchedKlines.iter_rows(named=True)}
            #---[2-2-2]: Dummy Filling Task
            else: fetchedKlines_dict = dict()
            #---[2-2-3]: Explicit Memory Release
            del fetchedKlines

            #[2-3]: Format Klines
            fetchTask['data'] = []
            for fetchedRange in fetchedRanges:
                efkts_expected = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                             mrktReg           = None, 
                                                                             timestamp_beg     = fetchedRange[0], 
                                                                             timestamp_end     = fetchedRange[1], 
                                                                             lastTickInclusive = True)
                fetchedKlines_formatted = []
                for efkt in efkts_expected:
                    kl_raw = fetchedKlines_dict.get(efkt, None)
                    #[2-3-1]: Expected Not Fetched - Fill With Dummy Klines
                    if kl_raw is None:
                        kl_dummy = (efkt, 
                                    func_gnitt(intervalID = KLINTERVAL, 
                                            timestamp  = efkt, 
                                            mrktReg    = None, 
                                            nTicks     = 1)-1,
                                    None,
                                    None,
                                    None, 
                                    None, 
                                    None, 
                                    None, 
                                    None, 
                                    None, 
                                    None,
                                    True,
                                    FORMATTEDDATATYPE_EMPTY)
                        fetchedKlines_formatted.append(kl_dummy)
                    #[2-3-2]: Expected Fetched - Reformat And Save
                    else:
                        (tOpen, 
                         pOpen,
                         pHigh,
                         pLow,
                         pClose,
                         vBase,
                         tClose,
                         vQuote,
                         nTrades,
                         vBaseTB,
                         vQuoteTB
                        ) = kl_raw
                        kl_formatted = (efkt,
                                        tClose,
                                        pOpen,
                                        pHigh,
                                        pLow,
                                        pClose,
                                        nTrades,
                                        vBase,
                                        vQuote,
                                        vBaseTB,
                                        vQuoteTB,
                                        True,
                                        FORMATTEDDATATYPE_FETCHED)
                        fetchedKlines_formatted.append(kl_formatted)
                        del fetchedKlines_dict[efkt]
                fetchTask['data'].append(fetchedKlines_formatted)

            #[2-4]: Status Update
            fetchTask['status'] = 'formatted'

        #[3]: formatted -> Dispatch Data
        if fetchTask['status'] == 'formatted':
            if cause == 'dm':
                if self.__dispatchHistoryData(fetchTask, 'kline', requestID, isLastCompletion, True):
                    fetchTask['data'] = None
                    fetchTask['status'] = 'complete'
                return
            #[3-1]: DM Cause Dispatch Block Check
            if cause == 'dm' and self.__binance_fetchRequests_dmCausePause:
                return

            #[3-2]: Dispatch Loop
            nChunks = len(fetchTask['data'])
            for chunkIdx, fetchedKlines_formatted in enumerate(fetchTask['data']):
                #[3-1]: Stream Cause
                if cause == 'stream':
                    #[3-1-1]: Buffer Insertion Position Search
                    sd_klines_buffer = self.__binance_TWM_StreamingData[symbol]['klines']['buffer']
                    idx_insertion    = len(sd_klines_buffer)
                    kl_fs_lastOpenTS = fetchedKlines_formatted[-1][KLINDEX_OPENTIME]
                    for kl_b_idx, kl_b in enumerate(sd_klines_buffer):
                        if kl_fs_lastOpenTS < kl_b[0]:
                            idx_insertion = kl_b_idx
                            break
                    #[3-1-2]: Buffer Insertion
                    sd_klines_buffer[idx_insertion:idx_insertion] = fetchedKlines_formatted

                #[3-2]: DM Cause
                elif cause == 'dm':
                    #[3-2-1]: Dispatch
                    isComplete = isLastCompletion and chunkIdx == nChunks-1
                    fResult_status = 'complete' if isComplete else 'fetching'
                    self.ipcA.sendFARR(targetProcess  = 'DATAMANAGER',
                                    functionResult = {'target':       'kline',
                                                        'fetchedRange': [fetchedKlines_formatted[0][KLINDEX_OPENTIME], fetchedKlines_formatted[-1][KLINDEX_CLOSETIME]], 
                                                        'status':       fResult_status, 
                                                        'data':         fetchedKlines_formatted}, 
                                    requestID      = requestID, 
                                    complete       = isComplete)
    
            #[3-4]: Explicit Memory Release
            fetchTask['data'] = None
            
            #[3-5]: Update Status
            fetchTask['status'] = 'complete'

    def __handleFetchTask_VISION_depth(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Process 'pending' & 'waitingResult' cases. If not in these cases, True will be returned
        isNextStep = self.__handleFetchTask_VISION_DBVF(fetchTask = fetchTask)
        if not isNextStep:
            return
        
        #[2]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[2-1]: Instances
            sd_symbol         = self.__binance_TWM_StreamingData[symbol]
            sd_quotePrecision = sd_symbol['quotePrecision']
            fetchedRanges     = fetchTask['fetchTarget'][1]
            fetchedDepths     = fetchTask['data']
            func_gnitt        = auxiliaries.getNextIntervalTickTimestamp

            #[2-2]: Preprocess Depths
            #---[2-2-1]: Fetched From Vision (In Bytes)
            if isinstance(fetchedDepths, bytes):
                #[2-2-1-1]: Zip File Read
                with zipfile.ZipFile(io.BytesIO(fetchedDepths)) as z:
                    fetchedDepths = polars.read_csv(source       = z.read(z.namelist()[0]), 
                                                    has_header   = False, 
                                                    infer_schema = False)

                #[2-2-1-2]: Header Check & Filtering
                if not fetchedDepths.is_empty() and not fetchedDepths[0, "column_2"].isdigit():
                    fetchedDepths = fetchedDepths[1:]

                #[2-2-1-3]: Aggregation
                if KLINTERVAL == '1M':
                    interval_expr = (polars.col("ts_dt").dt.truncate("1mo").dt.timestamp("ms") // 1000)
                elif KLINTERVAL == '1W':
                    interval_expr = (polars.col("ts_dt").dt.truncate("1w").dt.timestamp("ms") // 1000)
                else:
                    interval_sec = auxiliaries.KLINE_INTERVAL_SECs[KLINTERVAL]
                    interval_expr = (polars.col("ts_dt").dt.timestamp("ms") // 1000 // interval_sec) * interval_sec
                fetchedDepths = fetchedDepths.with_columns([polars.col("column_1").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts_dt"),
                                                            polars.col("column_2").cast(polars.Float64).alias("perc"),
                                                            polars.col("column_4").cast(polars.Float64).alias("notional")
                                                           ]).with_columns([interval_expr.alias("intervalTS")])
                fetchedDepths = fetchedDepths.group_by("intervalTS").agg([polars.struct(["perc", "notional"]).alias("pairs")])
                fetchedDepths_dict = {row["intervalTS"]: {p["perc"]: p["notional"] 
                                                          for p in row["pairs"]} 
                                                          for row in fetchedDepths.iter_rows(named=True)}
            #---[2-2-2]: Dummy Filling Task
            else: fetchedDepths_dict = dict()
            #---[2-2-3]: Explicit Memory Release
            del fetchedDepths

            #[2-3]: Format Depth Data
            fetchTask['data'] = []
            for fetchedRange in fetchedRanges:
                efdts_expected = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                      mrktReg           = None, 
                                                                      timestamp_beg     = fetchedRange[0], 
                                                                      timestamp_end     = fetchedRange[1], 
                                                                      lastTickInclusive = True)
                enfType = FORMATTEDDATATYPE_DUMMY if fetchTask['dummyFill'] else FORMATTEDDATATYPE_EMPTY
                binFormats = (0.2, 1.0, 2.0, 3.0, 4.0, 5.0)
                fetchedDepths_formatted = []
                for efdt in efdts_expected:
                    depth_raw = fetchedDepths_dict.get(efdt, None)
                    #[2-3-1]: Expected Not Fetched - Fill With Dummy Depth
                    if depth_raw is None:
                        depth_dummy = (efdt, 
                                       func_gnitt(intervalID = KLINTERVAL,
                                                  timestamp  = efdt,
                                                  mrktReg    = None,
                                                  nTicks     = 1)-1,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       None,
                                       True,
                                       enfType)
                        fetchedDepths_formatted.append(depth_dummy)
                    #[2-3-2]: Expected Fetched - Reformat And Save
                    else:
                        #[2-3-2-1]: Raw Bins
                        percs_sorted = {'bids': sorted((perc for perc in depth_raw if perc < 0), reverse = True),
                                        'asks': sorted((perc for perc in depth_raw if 0 < perc), reverse = False)}
                        bins_raw = {'bids': [], 'asks': []}
                        for dir in ('bids', 'asks'):
                            percs_sorted_dir = percs_sorted[dir]
                            bins_raw_dir     = bins_raw[dir]
                            for i, perc in enumerate(percs_sorted_dir):
                                if i == 0:
                                    binRange_beg = 0
                                    binRange_end = perc
                                    binValue     = depth_raw[perc]
                                else:
                                    binRange_beg = percs_sorted_dir[i-1]
                                    binRange_end = perc
                                    binValue     = depth_raw[perc]-depth_raw[binRange_beg]
                                bins_raw_dir.append((binRange_beg, binRange_end, binValue))
                                
                        #[2-3-2-2]: Bins Re-Distribution
                        bins_redistributed = {'bids': [], 'asks': []}
                        for dir in ('bids', 'asks'):
                            bins_raw_dir = bins_raw[dir]
                            bins_rd_dir  = bins_redistributed[dir]
                            bBeg_rd = 0.0
                            for bEnd_rd in binFormats:
                                bEnd_rd_abs = abs(bEnd_rd)
                                notionalSum = 0.0
                                for bBeg_raw, bEnd_raw, bValue_raw in bins_raw_dir:
                                    #[2-3-2-2-1]: Overshoot & Overlap Check
                                    bBeg_raw_abs = abs(bBeg_raw)
                                    bEnd_raw_abs = abs(bEnd_raw)
                                    if bEnd_rd_abs < bBeg_raw_abs: break
                                    r_min, r_max = min(bBeg_raw_abs, bEnd_raw_abs), max(bBeg_raw_abs, bEnd_raw_abs)
                                    overlap_width = min(bEnd_rd, r_max)-max(bBeg_rd, r_min)
                                    if overlap_width <= 0: continue
                                    #[2-3-2-2-2]: Notional Sum Update With Density-Based Redistribution
                                    raw_width = r_max-r_min
                                    if raw_width <= 0: continue
                                    density = bValue_raw/raw_width
                                    notionalSum += overlap_width*density
                                #[2-3-2-2-3]: Notional Sum Rounding & Appending
                                notionalSum = round(notionalSum, sd_quotePrecision)
                                bins_rd_dir.append(notionalSum)
                                #[2-3-2-2-4]: Target Bin Range Update
                                bBeg_rd = bEnd_rd

                        #[2-3-2-3]: Depth Formatting & Save
                        bins_rd_bids = bins_redistributed['bids']
                        bins_rd_asks = bins_redistributed['asks']
                        depth_formatted = (efdt, 
                                           func_gnitt(intervalID = KLINTERVAL,
                                                      timestamp  = efdt,
                                                      mrktReg    = None,
                                                      nTicks     = 1)-1,
                                           bins_rd_bids[5],
                                           bins_rd_bids[4],
                                           bins_rd_bids[3],
                                           bins_rd_bids[2],
                                           bins_rd_bids[1],
                                           bins_rd_bids[0],
                                           bins_rd_asks[0],
                                           bins_rd_asks[1],
                                           bins_rd_asks[2],
                                           bins_rd_asks[3],
                                           bins_rd_asks[4],
                                           bins_rd_asks[5],
                                           True,
                                           FORMATTEDDATATYPE_FETCHED)
                        fetchedDepths_formatted.append(depth_formatted)
                        del fetchedDepths_dict[efdt]
                fetchTask['data'].append(fetchedDepths_formatted)

            #[2-4]: Status Update
            fetchTask['status'] = 'formatted'
                
        #[3]: formatted -> Dispatch Data (VISION Fetch Is Only Used For DM Request, So Only DM Cause Is Considered)
        if fetchTask['status'] == 'formatted':
            if self.__dispatchHistoryData(fetchTask, 'depth', requestID, isLastCompletion, True):
                fetchTask['data'] = None
                fetchTask['status'] = 'complete'

    def __handleFetchTask_VISION_aggTrade(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Process 'pending' & 'waitingResult' cases. If not in these cases, True will be returned
        isNextStep = self.__handleFetchTask_VISION_DBVF(fetchTask = fetchTask)
        if not isNextStep:
            return
        
        #[2]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[2-1]: Instances
            sd_symbol            = self.__binance_TWM_StreamingData[symbol]
            sd_quantityPrecision = sd_symbol['quantityPrecision']
            sd_quotePrecision    = sd_symbol['quotePrecision']
            fetchedRanges        = fetchTask['fetchTarget'][1]
            fetchedAggTrades     = fetchTask['data'] #Polars Data Frame
            func_gnitt           = auxiliaries.getNextIntervalTickTimestamp

            #[2-2]: Preprocess AggTrades
            #---[2-2-1]: Fetched From Vision (In Bytes)
            if isinstance(fetchedAggTrades, bytes):
                #[2-2-1-1]: Zip File Read
                with zipfile.ZipFile(io.BytesIO(fetchedAggTrades)) as z:
                    fetchedAggTrades = polars.read_csv(source       = z.read(z.namelist()[0]), 
                                                       has_header   = False, 
                                                       infer_schema = False)

                #[2-2-1-2]: Header Check & Filtering
                if not fetchedAggTrades.is_empty() and not fetchedAggTrades[0, "column_6"].isdigit():
                    fetchedAggTrades = fetchedAggTrades[1:]

                #[2-2-1-3]: Aggregation
                timestamp_expr = polars.col("column_6").cast(polars.Int64)
                if KLINTERVAL == '1M':
                    interval_expr = (polars.from_epoch(timestamp_expr // 1000, time_unit="s").dt.truncate("1mo").dt.timestamp("ms") // 1000)
                elif KLINTERVAL == '1W':
                    interval_expr = (polars.from_epoch(timestamp_expr // 1000, time_unit="s").dt.truncate("1w").dt.timestamp("ms") // 1000)
                else:
                    interval_sec = auxiliaries.KLINE_INTERVAL_SECs[KLINTERVAL]
                    interval_expr = (timestamp_expr // (1000*interval_sec)) * interval_sec
                fetchedAggTrades = (fetchedAggTrades.lazy()
                                    .with_columns([polars.col("column_2").cast(polars.Float64).alias("price"),
                                                   polars.col("column_3").cast(polars.Float64).alias("qty"),
                                                   polars.col("column_1").cast(polars.Int64, strict=False).alias("aggregateID"),
                                                   polars.col("column_4").cast(polars.Int64, strict=False).alias("firstID"),
                                                   polars.col("column_5").cast(polars.Int64, strict=False).alias("lastID"),
                                                   polars.col("column_7").str.strip_chars().str.to_lowercase().is_in(['true', '1', 't']).alias("is_buyer")
                                                  ])
                                    .with_columns([(polars.col("price") * polars.col("qty")).alias("notional"),
                                                    (polars.col("lastID")-polars.col("firstID")+1).alias("nTrades"),
                                                    ((polars.col("aggregateID") >= 0) & (polars.col("firstID") >= 0)
                                                     & (polars.col("firstID") <= polars.col("lastID"))).fill_null(False).alias("validIDs"),
                                                    interval_expr.alias("intervalTS")
                                                  ])
                                    .group_by("intervalTS")
                                    .agg([polars.when(~polars.col("is_buyer")).then(polars.col("qty")).otherwise(0).sum().alias("qty_buy"),
                                          polars.when(polars.col("is_buyer")).then(polars.col("qty")).otherwise(0).sum().alias("qty_sell"),
                                          polars.when(~polars.col("is_buyer")).then(polars.col("nTrades")).otherwise(0).sum().alias("n_buy"),
                                          polars.when(polars.col("is_buyer")).then(polars.col("nTrades")).otherwise(0).sum().alias("n_sell"),
                                          polars.when(~polars.col("is_buyer")).then(polars.col("notional")).otherwise(0).sum().alias("not_buy"),
                                          polars.when(polars.col("is_buyer")).then(polars.col("notional")).otherwise(0).sum().alias("not_sell"),
                                          polars.col("validIDs").all().alias("validIDs")
                                         ])
                                    .collect(streaming=True))
                aggTrades_dict = {row[0]: list(row[1:7]) for row in fetchedAggTrades.iter_rows() if row[7]}
                invalidIntervals = set()
                if len(aggTrades_dict) != fetchedAggTrades.height:
                    invalidIntervals = {row[0] for row in fetchedAggTrades.iter_rows() if not row[7]}
                    self.__logger(message = f"Invalid AggTrade ID Range In Vision Archive. Affected Intervals Will Remain Empty. Symbol: {symbol}", logType = 'Warning', color = 'light_magenta')
            #---[2-2-2]: Dummy Filling Task
            else:
                aggTrades_dict = dict()
                invalidIntervals = set()
            #---[2-2-3]: Explicit Memory Release
            del fetchedAggTrades

            #[2-3]: Format AggTrades Data
            fetchTask['data'] = []
            for fetchedRange in fetchedRanges:
                efatts = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                     mrktReg           = None, 
                                                                     timestamp_beg     = fetchedRange[0], 
                                                                     timestamp_end     = fetchedRange[1], 
                                                                     lastTickInclusive = True)
                enfType = FORMATTEDDATATYPE_DUMMY if fetchTask['dummyFill'] else FORMATTEDDATATYPE_EMPTY
                aggTrades_formatted = []
                for efatt in efatts:
                    at_pp = aggTrades_dict.get(efatt, None)
                    #[2-3-1]: Expected Not Fetched - Fill With Dummy AggTrade
                    if at_pp is None:
                        at_dummy = (efatt,
                                    func_gnitt(intervalID = KLINTERVAL,
                                            timestamp  = efatt,
                                            mrktReg    = None,
                                            nTicks     = 1)-1,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    True,
                                    FORMATTEDDATATYPE_INCOMPLETE if efatt in invalidIntervals else enfType)
                        aggTrades_formatted.append(at_dummy)
                    #[2-3-2]: Expected Fetched - Tuplize And Save
                    else:
                        at_f = (efatt,
                                func_gnitt(intervalID = KLINTERVAL,
                                        timestamp  = efatt,
                                        mrktReg    = None,
                                        nTicks     = 1)-1,
                                round(at_pp[0], sd_quantityPrecision),
                                round(at_pp[1], sd_quantityPrecision),
                                at_pp[2],
                                at_pp[3],
                                round(at_pp[4], sd_quotePrecision),
                                round(at_pp[5], sd_quotePrecision),
                                True,
                                FORMATTEDDATATYPE_FETCHED)
                        aggTrades_formatted.append(at_f)
                        del aggTrades_dict[efatt]
                fetchTask['data'].append(aggTrades_formatted)

            #[2-4]: Status Update
            fetchTask['status'] = 'formatted'

        #[3]: formatted -> Dispatch Data (VISION Fetch Is Only Used For DM Request, So Only DM Cause Is Considered)
        if fetchTask['status'] == 'formatted':
            if self.__dispatchHistoryData(fetchTask, 'aggTrade', requestID, isLastCompletion, True):
                fetchTask['data'] = None
                fetchTask['status'] = 'complete'

    def __handleFetchTask_VISION_metric(self, symbol, cause, fetchTask, isLastCompletion, requestID):
        #[1]: Process 'pending' & 'waitingResult' cases. If not in these cases, True will be returned
        isNextStep = self.__handleFetchTask_VISION_DBVF(fetchTask = fetchTask)
        if not isNextStep:
            return

        #[2]: fetched -> Process Fetched Data
        if fetchTask['status'] == 'fetched':
            #[2-1]: Instances
            fetchedRanges  = fetchTask['fetchTarget'][1]
            fetchedMetrics = fetchTask['data']
            func_gnitt     = auxiliaries.getNextIntervalTickTimestamp

            #[2-2]: Preprocess Metrics
            #---[2-2-1]: Fetched From Vision (In Bytes)
            if isinstance(fetchedMetrics, bytes):
                #[2-2-1-1]: Zip File Read
                with zipfile.ZipFile(io.BytesIO(fetchedMetrics)) as z:
                    fetchedMetrics = polars.read_csv(source       = z.read(z.namelist()[0]),
                                                     has_header   = False, 
                                                     infer_schema = False)

                #[2-2-1-2]: Header Check & Filtering
                if not fetchedMetrics.is_empty():
                    firstRow_parsed = fetchedMetrics[0, "column_1"]
                    try:               datetime.strptime(firstRow_parsed, "%Y-%m-%d %H:%M:%S")
                    except ValueError: fetchedMetrics = fetchedMetrics[1:]

                #[2-2-1-3]: Aggregation (Interval-Aligned; Vision Metrics Files Are Not Guaranteed Sorted And May Contain Duplicate Rows, So Duplicates Are Dropped Here)
                if KLINTERVAL_METRICS == '1M':
                    interval_expr = (polars.col("ts_dt").dt.truncate("1mo").dt.timestamp("ms") // 1000)
                elif KLINTERVAL_METRICS == '1W':
                    interval_expr = (polars.col("ts_dt").dt.truncate("1w").dt.timestamp("ms") // 1000)
                else:
                    interval_sec  = auxiliaries.KLINE_INTERVAL_SECs[KLINTERVAL_METRICS]
                    interval_expr = ((polars.col("ts_dt").dt.timestamp("ms") // 1000 // interval_sec) * interval_sec)
                fetchedMetrics = fetchedMetrics.with_columns([polars.col("column_1").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts_dt"),
                                                              polars.col("column_3").cast(polars.Float64, strict=False).alias("open_interest"),
                                                              polars.col("column_4").cast(polars.Float64, strict=False).alias("open_interest_value"),
                                                              polars.col("column_7").cast(polars.Float64, strict=False).alias("long_short_ratio")
                                                             ]).with_columns([interval_expr.alias("intervalTS")])
                fetchedMetrics_dict = {}
                func_metricValue = self.__metricValue
                for row in fetchedMetrics.select(["intervalTS", "open_interest", "open_interest_value", "long_short_ratio"]).iter_rows():
                    timestamp, open_interest, open_interest_value, long_short_ratio = row
                    values = fetchedMetrics_dict.get(timestamp)
                    if values is None:
                        fetchedMetrics_dict[timestamp] = [func_metricValue(open_interest), func_metricValue(open_interest_value), func_metricValue(long_short_ratio)]
                    else:
                        if values[0] is None: values[0] = func_metricValue(open_interest)
                        if values[1] is None: values[1] = func_metricValue(open_interest_value)
                        if values[2] is None: values[2] = func_metricValue(long_short_ratio)
            #---[2-2-2]: Dummy Filling Task
            else: fetchedMetrics_dict = dict()
            #---[2-2-3]: Explicit Memory Release
            del fetchedMetrics

            #[2-3]: Format Metrics
            emts_5m_filled    = set()
            fetchTask['data'] = []
            for fetchedRange in fetchedRanges:
                emts_expected = auxiliaries.getTimestampList_byRange(intervalID        = KLINTERVAL, 
                                                                     mrktReg           = None, 
                                                                     timestamp_beg     = fetchedRange[0], 
                                                                     timestamp_end     = fetchedRange[1], 
                                                                     lastTickInclusive = True)
                enfType = FORMATTEDDATATYPE_DUMMY if fetchTask['dummyFill'] else FORMATTEDDATATYPE_INCOMPLETE
                metrics_formatted = []
                for emt in emts_expected:
                    emt_5m = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = emt, mrktReg = None, nTicks = 0)
                    emts_5m_filled.add(emt_5m)
                    metric_5m_raw = fetchedMetrics_dict.get(emt_5m, None)
                    #[2-3-1]: Missing Metric
                    if metric_5m_raw is None:
                        m_dummy = (emt, 
                                   func_gnitt(intervalID = KLINTERVAL, timestamp = emt, mrktReg = None, nTicks = 1)-1,
                                   None,
                                   None,
                                   None,
                                   True,
                                   enfType)
                        metrics_formatted.append(m_dummy)
                    #[2-3-2]: Expected Fetched And Complete - Reformat And Save
                    else:
                        m_formatted = (emt,
                                       func_gnitt(intervalID = KLINTERVAL, timestamp = emt, mrktReg = None, nTicks = 1)-1,
                                       metric_5m_raw[0],
                                       metric_5m_raw[1],
                                       metric_5m_raw[2],
                                       True,
                                       FORMATTEDDATATYPE_FETCHED if metric_5m_raw[0] is not None and metric_5m_raw[1] is not None and metric_5m_raw[2] is not None
                                       else FORMATTEDDATATYPE_INCOMPLETE if metric_5m_raw[0] is not None or metric_5m_raw[1] is not None or metric_5m_raw[2] is not None else enfType)
                        metrics_formatted.append(m_formatted)
                fetchTask['data'].append(metrics_formatted)

            #[2-4]: Unexpected Metrics
            tss_ue = set(fetchedMetrics_dict)-emts_5m_filled
            if tss_ue:
                normalExtras = {timestamp for timestamp in tss_ue if all(value is not None for value in fetchedMetrics_dict[timestamp])}
                tss_ue -= self.__summarizeHistoricalMetricExtras(symbol, cause, normalExtras, fetchedRanges)
                if tss_ue:
                    metricFieldNames = ('open_interest', 'open_interest_value', 'long_short_ratio')
                    missingFields = {timestamp: tuple(field for field, value in zip(metricFieldNames, fetchedMetrics_dict[timestamp]) if value is None)
                                     for timestamp in tss_ue if any(value is None for value in fetchedMetrics_dict[timestamp])}
                    tss_ue -= self.__summarizeHistoricalMetricExtras(symbol, cause, missingFields, fetchedRanges, missingFields = missingFields)
            for ts_ue in tss_ue:
                metric_ue = fetchedMetrics_dict[ts_ue]
                self.__logger(message = (f"Unexpected Metric Detected. It Will Be Disposed, But An User Attention Is Advised\n"
                                            f" * Symbol:    {symbol}\n"
                                            f" * Cause:     {cause}\n"
                                            f" * Timestamp: {ts_ue}\n"
                                            f" * Metric:    {metric_ue}"
                                        ), 
                                logType = 'Warning',
                                color   = 'light_magenta')

            #[2-5]: Status Update
            fetchTask['status'] = 'formatted'

        #[3]: formatted -> Dispatch Data
        if fetchTask['status'] == 'formatted':
            if cause == 'dm':
                if self.__dispatchHistoryData(fetchTask, 'metric', requestID, isLastCompletion, True):
                    fetchTask['data'] = None
                    fetchTask['status'] = 'complete'
                return

            #[3-2]: Dispatch Loop
            nChunks = len(fetchTask['data'])
            for chunkIdx, metrics_formatted in enumerate(fetchTask['data']):
                #[3-2-1]: Stream Cause (Gap-Fill, Buffer It Just Like The REST Handler Does)
                if cause == 'stream':
                    sd_metrics_buffer = self.__binance_TWM_StreamingData[symbol]['metrics']['buffer']
                    idx_insertion     = len(sd_metrics_buffer)
                    m_fs_lastOpenTS   = metrics_formatted[-1][METRICINDEX_OPENTIME]
                    for m_b_idx, m_b in enumerate(sd_metrics_buffer):
                        if m_fs_lastOpenTS < m_b[0]:
                            idx_insertion = m_b_idx
                            break
                    sd_metrics_buffer[idx_insertion:idx_insertion] = metrics_formatted

                #[3-2-2]: Poll Cause
                elif cause == 'poll':
                    for metric in metrics_formatted:
                        #[4-3-1]: Data Formatting
                        sd = {'e': 'metric',                              # Event type
                              'E': metric[METRICINDEX_OPENTIME],          # Open Time
                              'a': metric[METRICINDEX_CLOSETIME],         # Close Time
                              's': symbol,                                # Symbol
                              'o': metric[METRICINDEX_OPENINTEREST],      # Open Interest
                              'v': metric[METRICINDEX_OPENINTERESTVALUE], # Open Interest Value
                              'r': metric[METRICINDEX_LONGSHORTRATIO],    # Long Short Ratio
                              'x': metric[METRICINDEX_CLOSED]}            # Is This Metric Closed?
                        #[4-3-2]: Process Attempt
                        _symbol, _dType, _raiseUFlag = self.__processInternalStreamMessages_Metric(streamData = sd, ignoreFetchWaitCheck = True)
                        if _symbol is None: 
                            return
                        #[4-3-3]: Update Flag Raise
                        if _raiseUFlag:
                            self.__binance_TWM_StreamingData[_symbol]['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['metric']

                #[3-2-3]: DM Cause
                elif cause == 'dm':
                    isComplete = isLastCompletion and chunkIdx == nChunks-1
                    fResult_status = 'complete' if isComplete else 'fetching'
                    self.ipcA.sendFARR(targetProcess  = 'DATAMANAGER',
                                       functionResult = {'target':       'metric',
                                                         'fetchedRange': [metrics_formatted[0][METRICINDEX_OPENTIME], metrics_formatted[-1][METRICINDEX_CLOSETIME]], 
                                                         'status':       fResult_status,
                                                         'data':         metrics_formatted}, 
                                       requestID      = requestID,
                                       complete       = isComplete)

            #[3-3]: Explicit Memory Release
            fetchTask['data'] = None
            
            #[3-4]: Update Status
            fetchTask['status'] = 'complete'
    
    def __handleFetchTask_VISION_DBVF(self, fetchTask):
        #[1]: Instances
        task_status      = fetchTask['status']
        task_fetchTarget = fetchTask['fetchTarget']
        vExecutor        = self.__binance_visionExecutor
        func_dbvf        = self.__downloadBinanceVisionFile

        #[2]: pending -> Fetch Depth Snapshot From REST
        if task_status == 'pending':
            vFuture = vExecutor.submit(func_dbvf,
                                       file = task_fetchTarget[0])
            fetchTask['future'] = vFuture
            fetchTask['status'] = 'waitingResult'
            return False

        #[3]: waitingResult -> Check Result From The Vision Executor
        elif task_status == 'waitingResult':
            #[3-1]: Result Arrival Check
            dbvfFuture = fetchTask['future']
            if not dbvfFuture.done():
                return False
            #[3-2]: Result Arrived
            data = dbvfFuture.result()
            #---[3-2-1]: Fetch Failed, Retry 
            if data is None:
                fetchTask['future'] = None
                fetchTask['status'] = 'pending'
                return False
            #---[3-2-2]: Fetch Succeeded, Save Data and Update Status
            fetchTask['future'] = None
            fetchTask['data']   = data
            fetchTask['status'] = 'fetched'
            return True
        
        #[4]: Return True To Indicate The Current Step Is Beyond This Function's Scope 
        return True





    #---Accounts
    def __computeMaximumNumberOfAccountsActivation(self):
        #[1]: Instances
        ipSharingNumber = self.config_BinanceAPI['rateLimitIPSharingNumber']

        #[2]: Maximum Activation Number Computation (Per Rate Limit, The Strictest Wins)
        #---(The Read Interval Is Computed With A 1.1 Safety Margin, So The Same Margin Is Applied Here)
        maxActivationN_min = float('inf')
        for rateLimit in self.__binance_MarketExchangeInfo_RateLimits[_BINANCE_RATELIMITTYPE_REQUESTWEIGHT]:
            limit_budget   = rateLimit['limit']/ipSharingNumber*0.5
            maxActivationN = int((limit_budget*(_BINANCE_ACCOUNTDATAREADINTERVAL_MAX_NS/1e9))/(5*rateLimit['interval_sec']*1.1))
            maxActivationN_min = min(maxActivationN, maxActivationN_min)

        #[3]: Finally
        self.__binance_activatedAccounts_maxActivation = maxActivationN_min
    
    def __computeActivatedAccountsDataReadInterval(self):
        #[1]: Instances
        nActivatedAccounts = len(self.__binance_activatedAccounts_LocalIDs)
        ipSharingNumber    = self.config_BinanceAPI['rateLimitIPSharingNumber']

        #[2]: Minimum Read Interval Computation (Per Rate Limit, The Strictest Wins)
        #---(Budget: limit/ipSharingNumber*0.5 Per Interval / Usage: 5*nAccounts Per Read)
        readInterval_s_max = 0
        for rateLimit in self.__binance_MarketExchangeInfo_RateLimits[_BINANCE_RATELIMITTYPE_REQUESTWEIGHT]:
            limit_budget       = rateLimit['limit']/ipSharingNumber*0.5
            readInterval_sec   = (5*nActivatedAccounts*rateLimit['interval_sec'])/limit_budget*1.1
            readInterval_s_max = max(readInterval_s_max, readInterval_sec)

        #[3]: Interval Clamping
        readInterval_ns = readInterval_s_max*1e9
        readInterval_ns = max(readInterval_ns, _BINANCE_ACCOUNTDATAREADINTERVAL_MIN_NS)
        readInterval_ns = min(readInterval_ns, _BINANCE_ACCOUNTDATAREADINTERVAL_MAX_NS)

        #[4]: Finally
        self.__binance_activatedAccounts_readInterval_ns = readInterval_ns
    
    def __accountShadowLog(self, message):
        try:
            self.__logger(message=message, logType='Diagnostic', color='light_blue')
        except Exception:
            pass

    def enableAccountShadow(self, localID, enabled=False):
        """Observe authenticated accounts without affecting activation/trading."""
        streams = self.__accountShadowStreams
        reports = getattr(self, '_BinanceAPIManager__accountShadowReports', None)
        if reports is None:
            reports = self.__accountShadowReports = {}
        if enabled is not True:
            stream = streams.pop(localID, None)
            if stream is not None:
                # Teardown and diagnostics failures can never block removal.
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    reports[localID] = stream.diagnostics()
                except Exception:
                    reports[localID] = {'status': 'observer_failed'}
            return True
        if localID in streams:
            return True
        account = self.__binance_client_users.get(localID)
        if account is None:
            return False
        stream = None
        self.__accountShadowSequence = getattr(self, '_BinanceAPIManager__accountShadowSequence', 0)+1
        safeID = 'account-' + str(self.__accountShadowSequence)
        try:
            from live.core.exchange.account_shadow_stream import AccountShadowStream
            apiKey = getattr(account['accountInstance'], 'API_KEY', None)
            if not isinstance(apiKey, str) or not apiKey:
                raise ValueError('observer_key_unavailable')
            stream = AccountShadowStream(apiKey, accountID=safeID, logger=self.__accountShadowLog,
                restRequest=lambda function, **params: self.__callREST(function, _stage = 'account_listen_key', **params))
            streams[localID] = stream
            stream.start()
            reports.pop(localID, None)
            return True
        except Exception:
            streams.pop(localID, None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
            reports[localID] = {'status': 'worker_failed', 'accountID': safeID}
            self.__accountShadowLog('AccountShadow accountID='+safeID+' status=worker_failed')
            return False

    def getAccountShadowDiagnostics(self, localID):
        reports = getattr(self, '_BinanceAPIManager__accountShadowReports', {})
        stream = self.__accountShadowStreams.get(localID)
        try:
            return stream.diagnostics() if stream is not None else dict(reports.get(localID, {'status': 'disabled'}))
        except Exception:
            return {'status': 'observer_failed'}

    def __far_getAccountStreamDiagnostics(self, requester, requestID=None, localID=None, measurementOnly=False):
        if requester != 'MAIN':
            return {'result': False}
        if not isinstance(localID, str) or not localID:
            return {'result': False}
        try:
            if measurementOnly is True:
                stream = self.__accountShadowStreams.get(localID)
                return {'result': True, 'measurement': (stream.measurementCheckpoint()
                    if stream is not None else {'status': 'unavailable'})}
            return {'result': True, 'diagnostics': self.getAccountShadowDiagnostics(localID)}
        except Exception:
            return {'result': False}

    def __processAccountShadowStreams(self):
        # Budget checks are at most ten times per second, not each main loop.
        now = time.perf_counter_ns()
        if now < getattr(self, '_BinanceAPIManager__accountShadowNextBudget_ns', 0):
            return
        self.__accountShadowNextBudget_ns = now+100000000
        streams = tuple(self.__accountShadowStreams.values())
        # A key endpoint 429/418 defers every shadow key request on this IP.
        for stream in streams:
            try:
                if stream.budgetDeferred():
                    return
            except Exception:
                return
        for stream in streams:
            try:
                stream.grantBudget(lambda: self.__checkAPIRateLimit(
                    limitType=_BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight=1,
                    extraOnly=True, apply=True, printUpdated=False))
            except Exception:
                # Observer and optional-budget faults never alter main work.
                pass

    def __readActivatedAccountsData(self):
        #[1]: Status
        t_current_ns       = time.perf_counter_ns()
        nActivatedAccounts = len(self.__binance_activatedAccounts_LocalIDs)
        if nActivatedAccounts == 0:
            return
        if not ((self.__binance_activatedAccounts_readInterval_ns <= t_current_ns-self.__binance_activatedAccounts_lastDataRead_ns) or (self.__binance_activatedAccounts_dataReadRequest)):
            return
        
        #[2]: API Rate Limit Test
        if not self.__checkAPIRateLimit(limitType    = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, 
                                        weight       = nActivatedAccounts*5, 
                                        extraOnly    = False,
                                        apply        = True, 
                                        printUpdated = False):
            return
        
        #[3]: Account Data Read
        shadowStreams = self.__accountShadowStreams
        for localID in self.__binance_activatedAccounts_LocalIDs:
            account = self.__binance_client_users[localID]
            shadow = shadowStreams and shadowStreams.get(localID)
            if shadow:
                requestStart_ms = int(time.time() * 1000)
            measurementStartedAt = time.time()
            try:                   
                accountData = self.__callREST(account['accountInstance'].futures_account, _stage = 'futures_account', )
                if shadow:
                    received_ms = int(time.time() * 1000)
                errorMsg = None
            except Exception as e:
                accountData = None
                errorMsg = self.__activationError(e, 'GET_ACCOUNT')['errorCode']

            if accountData is None:
                if shadow:
                    try:
                        shadow.recordRESTFailure(requestStart_ms, int(time.time()*1000))
                    except Exception:
                        pass
                account['nConsecutiveDataReadFails'] += 1
                if (_BINANCE_ACCOUNTDATAREADTOLERATEDCONSECUTIVEFAILS < account['nConsecutiveDataReadFails']):
                    self.__logger(message = f"Account Data Read Failed More Than {_BINANCE_ACCOUNTDATAREADTOLERATEDCONSECUTIVEFAILS} Times Consecutively.\n * {errorMsg}", logType = 'Warning', color = 'light_red')
            else:
                account['nConsecutiveDataReadFails'] = 0
                accountData['_measurementCompletedAt'] = time.time()
                accountData['_measurementStartedAt'] = measurementStartedAt
                self.ipcA.sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAccountDataReceival', functionParams = {'localID': localID, 'accountData': accountData}, farrHandler = None)
                if shadow:
                    try:
                        shadow.submitSnapshot(accountData, requestStart_ms, received_ms, owned=True)
                    except Exception:
                        # Observer failure must not alter the authoritative read.
                        try:
                            shadow._gap('snapshot_rejected')
                        except Exception:
                            pass

        #[4]: Trackers Update
        self.__binance_activatedAccounts_lastDataRead_ns = t_current_ns
        self.__binance_activatedAccounts_dataReadRequest = False
    
    def __checkCreatedOrdersCompletion(self, localID = None):
        #[1]: Check Setup
        completedOrders = []
        completionFailed = False

        #[2]: Check Loop
        for orderKey, createdOrder in self.__binance_createdOrders.items():
            if localID is not None and orderKey[0] != localID:
                continue
            coID = orderKey[1]
            #[2-1]: Last Check Time
            t_current_ns = time.perf_counter_ns()
            if not (_BINANCE_CREATEDORDERCHECKINTERVAL_NS <= t_current_ns-createdOrder['lastCheckTime']): 
                continue

            #[2-2]: API Rate Limit Update
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, 
                                            weight    = 1, 
                                            extraOnly = False, 
                                            apply     = True):
                continue

            #[2-3]: Last Check Time Update
            createdOrder['lastCheckTime'] = t_current_ns

            #[2-4]: Order Check
            order_fromServer           = None
            apiError_orderDoesNotExist = False
            #---[2-4-1]: Order Status Read Attempt
            try: 
                order_fromServer = self.__callREST(self.__binance_client_users[createdOrder['localID']]['accountInstance'].futures_get_order, _stage = 'futures_get_order', symbol            = createdOrder['positionSymbol'],
                                                                                                                             origClientOrderId = coID)
            except binance.exceptions.BinanceAPIException as e:
                if e.code == -2013: 
                    apiError_orderDoesNotExist = True
                else:
                    self.__logger(message = f"An unexpected API error occurred while attempting to check created order status for {createdOrder['localID']}-{createdOrder['positionSymbol']}. \n * {str(e)}", 
                                  logType = 'Error', 
                                  color   = 'light_red')
            except Exception as e:
                self.__logger(message = f"An unexpected error occurred while attempting to check created order status for {createdOrder['localID']}-{createdOrder['positionSymbol']}. \n * {str(e)}", 
                              logType = 'Error', 
                              color   = 'light_red')

            if order_fromServer is not None:
                try:
                    executed = float(order_fromServer['executedQty'])
                    original = float(order_fromServer['origQty'])
                    isComplete = _BINANCE_ORDERSTATUS_INTERPRETATION[order_fromServer['status']]
                    if (order_fromServer['clientOrderId'] != coID
                            or order_fromServer.get('symbol', createdOrder['positionSymbol']) != createdOrder['positionSymbol']
                            or order_fromServer['side'] not in ('BUY', 'SELL') or not order_fromServer['type']
                            or ('orderIdentity' in createdOrder and createdOrder['orderIdentity'] != (order_fromServer['side'], order_fromServer['type'], original))
                            or not math.isfinite(original)
                            or (order_fromServer['status'] == 'FILLED' and executed != original)
                            or not (createdOrder.get('observedExecutedQuantity', createdOrder['lastExecutedQuantity']) <= executed <= original)):
                        order_fromServer = None
                except (KeyError, TypeError, ValueError, OverflowError):
                    order_fromServer = None
            
            #---[2-4-2]: Read Result Interpretation
            #------[2-4-2-1]: Result Received
            if order_fromServer is not None:
                #[2-4-2-1-1]: Execution Progress Check
                wasUnconfirmed   = createdOrder['unconfirmed']
                executedQuantity = executed
                isNewlyExecuted  = (createdOrder['lastExecutedQuantity'] < executedQuantity)
                createdOrder['unconfirmed'] = False
                createdOrder['nCheckFails'] = 0
                createdOrder['hadCheckError'] = False
                createdOrder['observedExecutedQuantity'] = executedQuantity
                cancellationPending = createdOrder.get('cancellationPending', False)
                if order_fromServer['status'] == 'PENDING_CANCEL':
                    createdOrder['cancellationPending'] = True
                    continue
                if not (isComplete or isNewlyExecuted or wasUnconfirmed or cancellationPending): #First Confirmation Of An Ambiguous Order Always Dispatches (Moves Account OCR Out Of DISPATCHED)
                    continue

                #[2-4-2-1-2]: Average Price Completion (avgPrice Removed From Order Responses After CM Migration)
                averagePrice = self.__getValidOrderAveragePrice(order_fromServer.get('avgPrice'))
                if averagePrice is None and 0 < executedQuantity:
                    averagePrice = self.__fetchOrderAveragePrice(client         = self.__binance_client_users[createdOrder['localID']]['accountInstance'], 
                                                                 positionSymbol = createdOrder['positionSymbol'], 
                                                                 orderID        = order_fromServer['orderId'])
                    if averagePrice is None: #Retry On The Next Check - The Order Remains Tracked
                        self.__logger(message = f"Average price is unavailable for {createdOrder['localID']}-{createdOrder['positionSymbol']}. The dispatch will be re-attempted on the next check.", 
                                      logType = 'Warning', 
                                      color   = 'light_magenta')
                        continue

                #[2-4-2-1-3]: Tracker Update
                createdOrder['lastExecutedQuantity'] = executedQuantity
                createdOrder['cancellationPending'] = False

                #[2-4-2-1-4]: Confirmation Logging
                if wasUnconfirmed:
                    self.__logger(message = f"An ambiguous order for {createdOrder['localID']}-{createdOrder['positionSymbol']} has been confirmed to exist on the server. (Status: {order_fromServer['status']})", 
                                  logType = 'Update', 
                                  color   = 'light_blue')

                #[2-4-2-1-5]: Response Dispatch
                self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                                   functionResult = {'localID':        createdOrder['localID'], 
                                                     'positionSymbol': createdOrder['positionSymbol'], 
                                                     'responseOn':     'CREATEORDER', 
                                                     'result':         True,
                                                     'orderResult':    {'clientOrderId':    order_fromServer['clientOrderId'],
                                                                        'status':           order_fromServer['status'],
                                                                        'type':             order_fromServer['type'],
                                                                        'side':             order_fromServer['side'],
                                                                        'averagePrice':     averagePrice,
                                                                        'originalQuantity': original,
                                                                        'executedQuantity': executedQuantity},
                                                     'failType':       None,
                                                     'errorMessage':   None}, 
                                   requestID = createdOrder['IPCRID'], 
                                   complete  = isComplete)
                
                #[2-4-2-1-6]: Completion Handling
                if isComplete:
                    completedOrders.append(orderKey)

            #------[2-4-2-2]: Order Not Found
            elif apiError_orderDoesNotExist:
                #[2-4-2-2-1]: Threshold Check
                createdOrder['nCheckFails'] += 1
                if createdOrder['nCheckFails'] < _BINANCE_CREATEDORDERCANCELLATIONTHRESHOLD:
                    continue

                #[2-4-2-2-2]: Fail Type Determination
                #---Unconfirmed: Confirmed Not Placed (Safe To Regenerate)
                #---Confirmed:   A Previously Seen Order Vanished (State Unknown, Must Not Regenerate)
                if createdOrder['unconfirmed'] and not createdOrder.get('hadCheckError'): fr_failType = 'NOTPLACED'
                else:                           fr_failType = 'ORDERSTATEUNKNOWN'
                if fr_failType == 'ORDERSTATEUNKNOWN':
                    completionFailed = True

                #[2-4-2-2-3]: Response Dispatch
                self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                                   functionResult = {'localID':        createdOrder['localID'], 
                                                     'positionSymbol': createdOrder['positionSymbol'], 
                                                     'responseOn':     'CREATEORDER', 
                                                     'result':         False,
                                                     'orderResult':    None,
                                                     'failType':       fr_failType,
                                                     'errorMessage':   None}, 
                                   requestID = createdOrder['IPCRID'], 
                                   complete  = True)
                self.__logger(message = f"A created order for {createdOrder['localID']}-{createdOrder['positionSymbol']} check loop terminated as the order could not be found on the server. (Fail Type: {fr_failType})", 
                              logType = 'Warning', 
                              color   = 'light_magenta')
                completedOrders.append(orderKey)

            #------[2-4-2-3]: Unexpectancy
            else:
                #[2-4-2-3-1]: Threshold Check
                createdOrder['hadCheckError'] = True
                createdOrder['nCheckFails'] += 1
                if createdOrder['nCheckFails'] < _BINANCE_CREATEDORDERCANCELLATIONTHRESHOLD:
                    continue

                #[2-4-2-3-2]: Response Dispatch (State Unknown, Must Not Regenerate)
                completionFailed = True
                self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                                   functionResult = {'localID':        createdOrder['localID'], 
                                                     'positionSymbol': createdOrder['positionSymbol'], 
                                                     'responseOn':     'CREATEORDER', 
                                                     'result':         False,
                                                     'orderResult':    None,
                                                     'failType':       'ORDERSTATEUNKNOWN',
                                                     'errorMessage':   None}, 
                                   requestID = createdOrder['IPCRID'], 
                                   complete  = True)
                self.__logger(message = f"A created order for {createdOrder['localID']}-{createdOrder['positionSymbol']} check loop terminated due to consecutive unexpected errors. The order state is unknown - manual check advised.", 
                              logType = 'Warning', 
                              color   = 'light_red')
                completedOrders.append(orderKey)
                
        #[3]: Completed Orders Clearing
        for orderKey in completedOrders:
            del self.__binance_createdOrders[orderKey]
        return not completionFailed

    def __removeCreatedOrders(self, localID):
        #[1]: Instances
        cos = self.__binance_createdOrders

        #[2]: Removal Targets Selection
        orderKeys_remove = [orderKey for orderKey in cos if orderKey[0] == localID]
        for orderKey in orderKeys_remove:
            del cos[orderKey]

    def __cancelATMOpenOrders(self, client, localID):
        #[1]: Open Orders Fetch
        #---[1-1]: API Rate Limit Check (All-Symbol Open Orders Query)
        if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, 
                                        weight    = 40, 
                                        extraOnly = False, 
                                        apply     = True):
            return (False, 'APIRATELIMITREACHED')
        #---[1-2]: Fetch
        try:
            openOrders = self.__callREST(client.futures_get_open_orders, _stage = 'futures_get_open_orders', )
        except Exception:
            return (False, 'OPENORDERSFETCHFAILED')
        #---[1-3]: Validate Before Cancelling Any Orders
        if not isinstance(openOrders, list):
            return (False, 'OPENORDERSRESPONSEINVALID')
        for oo in openOrders:
            if not isinstance(oo, dict) or not isinstance(oo.get('clientOrderId'), str):
                return (False, 'OPENORDERSRESPONSEINVALID')
            if oo['clientOrderId'].startswith('ATMTHETA') and (not isinstance(oo.get('symbol'), str) or not oo['symbol']):
                return (False, 'OPENORDERSRESPONSEINVALID')
            tracker = self.__binance_createdOrders.get((localID, oo['clientOrderId']))
            if (oo['clientOrderId'].startswith('ATMTHETA') and tracker is not None
                    and (tracker['localID'] != localID or tracker['positionSymbol'] != oo['symbol'])):
                return (False, 'ORDERIDENTITYMISMATCH')
    
        #[2]: ATM Orders Cancellation
        failed = False
        for oo in openOrders:
            #[2-1]: ATM Order Check
            coID = oo['clientOrderId']
            if not coID.startswith('ATMTHETA'):
                continue

            #[2-2]: API Rate Limit Check
            if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_ORDERS, weight = 1, apply = True):
                return (False, 'APIRATELIMITREACHED')

            #[2-3]: Cancellation
            try:
                orderResponse = self.__callREST(client.futures_cancel_order, _stage = 'futures_cancel_order', symbol            = oo['symbol'],
                                                            origClientOrderId = coID)
            except binance.exceptions.BinanceAPIException as e:
                tracker = self.__binance_createdOrders.get((localID, coID))
                if (e.code == -2011 and tracker is not None
                        and tracker['localID'] == localID and tracker['positionSymbol'] == oo['symbol']):
                    continue #The Existing Tracker Must Confirm The Final State
                failed = True
                continue
            except Exception:
                failed = True
                continue

            #[2-4]: Explicit Final-State Validation (Untracked Orders Have No Later Status Check)
            try:
                executed = float(orderResponse['executedQty'])
                original = float(orderResponse['origQty'])
                if (orderResponse['clientOrderId'] != coID
                        or orderResponse['symbol'] != oo['symbol']
                        or not _BINANCE_ORDERSTATUS_INTERPRETATION[orderResponse['status']]
                        or orderResponse['side'] not in ('BUY', 'SELL') or not orderResponse['type']
                        or ('side' in oo and orderResponse['side'] != oo['side'])
                        or ('type' in oo and orderResponse['type'] != oo['type'])
                        or ('origQty' in oo and original != float(oo['origQty']))
                        or not math.isfinite(original) or not (0 <= executed <= original)
                        or (orderResponse['status'] == 'FILLED' and executed != original)):
                    failed = True
            except (KeyError, TypeError, ValueError, OverflowError):
                failed = True
    
        #[3]: Result Return
        if failed:
            return (False, 'CANCELORDERFAILED')
        return (True, None)

    @staticmethod
    def __getValidOrderAveragePrice(value):
        if isinstance(value, bool): return None
        try: value = float(value)
        except (TypeError, ValueError, OverflowError): return None
        return value if math.isfinite(value) and 0 < value else None

    def __fetchOrderAveragePrice(self, client, positionSymbol, orderID):
        #[1]: Trades Fetch (avgPrice Removed From Order Responses After CM Migration)
        if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 5, extraOnly = False, apply = True):
            return None
        try:
            trades = self.__callREST(client.futures_account_trades, _stage = 'futures_account_trades', symbol = positionSymbol)
        except Exception as e:
            self.__logger(message = f"Order trades fetch failed for {positionSymbol} (Order ID: {orderID}).\n * {e}", 
                          logType = 'Warning', 
                          color   = 'light_magenta')
            return None

        #[2]: Volume Weighted Average Price Computation
        notional = 0.0
        quantity = 0.0
        for trade in trades:
            if int(trade['orderId']) != int(orderID): #Filter Explicitly In Case The Server Ignores The orderId Parameter
                continue
            t_quantity = float(trade['qty'])
            notional  += float(trade['price'])*t_quantity
            quantity  += t_quantity
        if quantity == 0:
            return None
        return self.__getValidOrderAveragePrice(notional/quantity)

    #---System
    def __logger(self, message, logType, color):
        if logType != 'Diagnostic' and not self.config_BinanceAPI[f'print_{logType}']: return
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        print(termcolor.colored(f"[BINANCEAPI-{time_str}] {message}", color))
    #Manager Internal Functions END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Server Response Handlers -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __TWM_getStreamReceiverFunction(self, connection):
        buffer_append = connection['buffer'].append
        def receiver(streamContents):
            buffer_append(streamContents)
        return receiver

    def __diagnosePaperNoTrade(self, sd, event, reason, symbol = None, opened = None, nextTS = None):
        # Best-Effort Diagnostics For Every Live Analyzer; Emit State Changes Only.
        try:
            if not _diagnosticsEnabled() or not any(sub['subscriber'].startswith('ANALYZER') for sub in sd['subscriptions']):
                return
            now = time.time()
            minute = int(now//60)
            diagnostic = sd.setdefault('paperNoTradeDiagnostic', {})
            if event == 'unready':
                if diagnostic.get('unreadyMinute') == minute:
                    return
                diagnostic['unreadyMinute'] = minute
                connection = self.__binance_TWM_Connections.get(sd.get('connectionID_MAIN'))
                reasons = []
                if not getattr(self, '_BinanceAPIManager__connection_serverAvailable', False): reasons.append('disconnected')
                if getattr(self, '_BinanceAPIManager__binance_TWM_Restart', None) is not None: reasons.append('restart')
                if connection is None: reasons.append('connection_missing')
                elif (connection.get('status') != TWMSTATUS_READY
                      or connection.get('connectionName_market') is None
                      or connection.get('connectionName_public') is None): reasons.append('connection_preparing')
                if sd.get('connectionID_EXPIRED') is not None: reasons.append('connection_handover')
                if sd['klines']['waitingFetch'] or sd['klines']['buffer']: reasons.append('kline_recovery')
                if sd['aggTrades']['waitingFetch'] or sd['aggTrades']['buffer']: reasons.append('trade_recovery')
                reason = ','.join(reasons) or reason
                diagnostic['recoveryReason'] = reason
            elif event == 'recreated':
                reason += ':'+diagnostic.pop('recoveryReason', 'unspecified')
                diagnostic.pop('unreadyMinute', None)
            if diagnostic.get('minute') != minute:
                diagnostic['minute'], diagnostic['sent'] = minute, set()
            key = (event, reason)
            if diagnostic.get('lastEvent') == key:
                return
            if key in diagnostic['sent'] or len(diagnostic['sent']) >= 6:
                return
            diagnostic['sent'].add(key)
            diagnostic['lastEvent'] = key
            if symbol is None:
                symbol = diagnostic.get('symbol')
                if symbol is None:
                    symbol = next(name for name, data in self.__binance_TWM_StreamingData.items() if data is sd)
            diagnostic['symbol'] = symbol
            if opened is None:
                opened = min(sd.get('paperNoTrade', {}).get('minutes', {}), default = None)
            if nextTS is None:
                nextTS = min((sub['paperNoTradeNextTS'] for sub in sd['subscriptions']
                              if sub['subscriber'].startswith('ANALYZER')
                              and 'paperNoTradeNextTS' in sub), default = None)
            _diagnostic('market_no_trade_guard', symbol = symbol, stage = event, reason = reason)
            if event == 'unready':
                _incident('market_no_trade_unavailable', symbol = symbol, reason = reason)
            elif event == 'recreated':
                _incident('market_no_trade_unavailable', recovered = True, symbol = symbol)
        except Exception:
            pass

    def __getPaperNoTradeState(self, sd, observeHandover = False):
        # Confirmed Empty Minutes Serve All Live Analyzers; Market Storage Is Untouched.
        state = sd.get('paperNoTrade')
        if not any(sub['subscriber'].startswith('ANALYZER') for sub in sd['subscriptions']):
            return None
        connectionID = sd.get('connectionID_MAIN')
        connection = self.__binance_TWM_Connections.get(connectionID)
        healthy = (getattr(self, '_BinanceAPIManager__connection_serverAvailable', False)
                   and getattr(self, '_BinanceAPIManager__binance_TWM_Restart', None) is None
                   and connection is not None and connection.get('status') == TWMSTATUS_READY
                   and connection.get('connectionName_market') is not None
                   and connection.get('connectionName_public') is not None
                   and not sd['klines']['waitingFetch'] and not sd['klines']['buffer']
                   and not sd['aggTrades']['waitingFetch'] and not sd['aggTrades']['buffer'])
        if not healthy:
            if state is not None:
                state['warmup'] = True
                self.__diagnosePaperNoTrade(sd, 'unready', 'state_unavailable')
            return None
        # A Healthy Main May Collect Proof While The Old Socket Retires.
        # Publication Still Waits For Retirement; It Must Not Reset The Main's
        # Already Valid Evidence Merely Because The Expired Flag Is Present.
        if sd.get('connectionID_EXPIRED') is not None and not observeHandover:
            self.__diagnosePaperNoTrade(sd, 'unready', 'state_unavailable')
            return None
        if state is None or state['connectionID'] != connectionID or state['warmup']:
            previous = state
            # Keep Unresolved Positive Minutes Across Recovery; A Later Zero
            # Must Never Bypass Them. The Partial Reconnection Minute Is Excluded.
            state = {'connectionID': connectionID, 'startTS': int(time.time()//60)*60,
                     'token': time.monotonic_ns(), 'warmup': False, 'minutes': {},
                     'required': set() if state is None else state['required'],
                     'lastEvent': -1, 'lastOpen': -1, 'lastTradeTS': None, 'hasZero': False}
            sd['paperNoTrade'] = state
            if previous is not None:
                self.__diagnosePaperNoTrade(sd, 'recreated',
                                           'connection_changed' if previous['connectionID'] != connectionID else 'warmup')
        return state

    def __observePaperNoTrade(self, connection, data, event):
        if event != _BINANCE_TWM_STREAMDATATYPE_KLINE:
            return
        symbol = data.get('ps')
        sd = self.__binance_TWM_StreamingData.get(symbol)
        if sd is None:
            return
        kline = data.get('k', {})
        existing = sd.get('paperNoTrade')
        # Retiring Sockets Cannot Supply Zero Proof Or Reset Main Evidence.
        # Positive Reports Still Block Synthetic Closure Conservatively.
        if connection.get('connectionID') != sd.get('connectionID_MAIN'):
            if (existing is not None and type(kline) is dict
                    and type(kline.get('n')) is int and kline['n'] > 0
                    and type(kline.get('t')) is int):
                opened = kline['t']//1000
                if opened >= existing['startTS']:
                    existing['required'].add(opened)
                if opened in existing['minutes']:
                    existing['minutes'][opened]['blocked'] = True
            return
        if type(kline) is not dict:
            if existing is not None:
                existing['warmup'] = True
            return
        # In-Progress Positive Klines Need Only A Minute Barrier, Without
        # Connection Or Decimal Checks.
        rawOpen = kline.get('t')
        if (existing is not None and kline.get('x') is False
                and type(kline.get('n')) is int and kline['n'] > 0 and type(rawOpen) is int):
            opened = rawOpen//1000
            if opened in existing['minutes']:
                existing['minutes'][opened]['blocked'] = True
            if (opened >= existing['startTS'] and opened >= existing['lastOpen']
                    and type(data.get('E')) is int and data['E'] > existing['lastEvent']):
                existing['required'].add(opened)
            return
        state = self.__getPaperNoTradeState(sd, observeHandover = True)
        if state is None:
            if existing is None:
                return
            try:
                if (kline.get('x') is True and type(kline.get('n')) is int and kline['n'] == 0
                        and type(rawOpen) is int and rawOpen % 60000 == 0
                        and kline.get('i') == '1m' and kline.get('T') == rawOpen+59999
                        and type(data.get('E')) is int and data['E'] >= rawOpen+60000
                        and all(type(kline.get(key)) is str and Decimal(kline[key]) == 0 for key in ('v', 'q', 'V', 'Q'))):
                    self.__diagnosePaperNoTrade(sd, 'skipped', 'state_unavailable', symbol, rawOpen//1000)
            except Exception:
                pass
            return
        if connection.get('connectionID') != state['connectionID']:
            state['warmup'] = True
            return
        try:
            kline = data['k']
            opened, closed, eventTime = kline['t'], kline['T'], data['E']
            if (type(opened) is not int or type(closed) is not int or type(eventTime) is not int
                    or opened < 0 or opened % 60000 or closed != opened+59999
                    or kline.get('i') != '1m' or type(kline['x']) is not bool
                    or type(kline['n']) is not int or kline['n'] < 0
                    or (kline['x'] and eventTime < closed+1)
                    or any(type(kline[key]) is not str for key in ('v', 'q', 'V', 'Q'))):
                raise ValueError('Invalid one-minute Kline boundary or fields')
            opened //= 1000
            zero = False
            if kline['n'] == 0:
                values = [Decimal(kline[key]) for key in ('v', 'q', 'V', 'Q')]
                if any(not value.is_finite() or value < 0 for value in values):
                    raise ValueError('Invalid Kline volumes')
                zero = all(value == 0 for value in values)
            previous = state['minutes'].get(opened)
            if not zero and ((opened >= state['startTS'] and opened >= state['lastOpen']) or previous is not None):
                state['required'].add(opened)
                if previous is not None:
                    previous['blocked'] = True
            # Duplicates And Reversed Messages Cannot Create Or Refresh Proof.
            if eventTime <= state['lastEvent'] or opened < state['lastOpen']:
                return
            state['lastEvent'], state['lastOpen'] = eventTime, opened
            if opened < state['startTS']:
                if kline['x'] and zero:
                    self.__diagnosePaperNoTrade(sd, 'skipped', 'before_start', symbol, opened)
                return
            if kline['x'] and zero and previous is None:
                state['minutes'][opened] = {'zero': zero, 'blocked': opened in state['required'],
                                             'received': time.monotonic()}
                state['hasZero'] = True
            elif previous is not None and not kline['x']:
                previous['blocked'] = True
        except Exception as e:
            state['warmup'] = True
            self.__logger(message = f"Paper No-Trade Evidence Rejected. symbol={symbol} error={e}",
                          logType = 'Warning', color = 'light_magenta')

    def __recordPaperAggTradeClose(self, sd, sub, interval):
        if ('paperNoTrade' not in sd or not sub['subscriber'].startswith('ANALYZER') or not interval[ATINDEX_CLOSED]):
            return
        state = sd['paperNoTrade']
        if sub.get('paperNoTradeToken') != state['token']:
            sub['paperNoTradeToken'] = state['token']
            sub['paperNoTradeNextTS'] = max(state['startTS'], sub.get('paperNoTradeRegisteredTS', state['startTS']))+60
        resolved = sub.setdefault('paperNoTradeResolved', set())
        resolved.add(interval[0])
        while sub['paperNoTradeNextTS'] in resolved:
            sub['paperNoTradeNextTS'] += 60
        if state['lastTradeTS'] == interval[0]:
            state['lastTradeTS'] = None
        if not state['hasZero']:
            if all(not other['subscriber'].startswith('ANALYZER')
                   or interval[0] in other.get('paperNoTradeResolved', ()) for other in sd['subscriptions']):
                state['required'].discard(interval[0])
            sub['paperNoTradeResolved'] = {ts for ts in resolved if ts >= interval[0] or ts in state['required']}

    def __announcePaperNoTrade(self, symbol, sd, timingPhase):
        if not sd.get('paperNoTrade', {}).get('hasZero', False):
            return
        state = self.__getPaperNoTradeState(sd)
        if state is None:
            return
        # The Symbol's Main Multiplexed Queue Must Be Drained. An Unrelated
        # Connection Does Not Block This Symbol's Confirmation.
        connection = self.__binance_TWM_Connections[state['connectionID']]
        if connection['buffer']:
            self.__diagnosePaperNoTrade(sd, 'deferred', 'connection_buffer', symbol)
            return
        trades = sd['aggTrades']
        active = trades['lastInterval']
        for sub in sd['subscriptions']:
            if (not sub['subscriber'].startswith('ANALYZER')
                    or sub['fID_aggTrade'] is None):
                continue
            if sub.get('paperNoTradeToken') != state['token']:
                sub['paperNoTradeToken'] = state['token']
                sub['paperNoTradeNextTS'] = max(state['startTS'], sub.get('paperNoTradeRegisteredTS', state['startTS']))+60
            resolved = sub.setdefault('paperNoTradeResolved', set())
            opened = sub['paperNoTradeNextTS']
            while opened in resolved:
                opened += 60
            sub['paperNoTradeNextTS'] = opened
            if opened not in state['minutes'] and state['minutes']:
                self.__diagnosePaperNoTrade(sd, 'deferred',
                                           'before_frontier' if min(state['minutes']) < opened else 'frontier_missing_evidence', symbol,
                                           min(state['minutes']), opened)
            while opened in state['minutes']:
                evidence = state['minutes'][opened]
                if (not evidence['zero'] or evidence['blocked']
                        or time.time() < opened+60+_BINANCE_TWM_AGGTRADECLOSEGRACE_S
                        or time.monotonic()-evidence['received'] < _BINANCE_TWM_AGGTRADECLOSEGRACE_S
                        or any(ts <= opened and ts not in resolved for ts in state['required'])
                        or (active is not None and not active[ATINDEX_CLOSED]
                            and active[0] <= opened and active[0] not in resolved)
                        or opened in trades['aggTrades']
                        or self.__getPaperNoTradeState(sd) is not state
                        or connection['buffer']):
                    # Keep The Original Guard And Its Short-Circuit Order Unchanged.
                    # Routine Wall/Receive Grace Alone Does Not Need A Diagnostic.
                    try:
                        reason = None
                        if not evidence['zero'] or evidence['blocked']: reason = 'conflicting_evidence'
                        elif any(ts <= opened and ts not in resolved for ts in state['required']): reason = 'unresolved_positive'
                        elif (active is not None and not active[ATINDEX_CLOSED]
                              and active[0] <= opened and active[0] not in resolved): reason = 'active_trade'
                        elif opened in trades['aggTrades']: reason = 'stored_trade'
                        elif sd.get('paperNoTrade') is not state or state['warmup']: reason = 'state_changed'
                        elif connection['buffer']: reason = 'connection_buffer'
                        if reason is not None:
                            self.__diagnosePaperNoTrade(sd, 'deferred', reason, symbol, opened, sub['paperNoTradeNextTS'])
                    except Exception:
                        pass
                    break
                # The Original Mutable AggTrade Interval, IDs And Storage Are
                # Untouched. Real And Original Dummy Closures Still Follow Later.
                interval = (opened, opened+59, None, None, None, None, None, None,
                            True, FORMATTEDDATATYPE_DUMMY)
                params = {'symbol': symbol, 'aggTrade': interval,
                          'paperEarlyClose': True, 'confirmedNoTrade': True}
                if opened % 300 == timingPhase*60:
                    params = _sampledStreamParams(params, sub, symbol, opened, timingPhase, 'aggTrade')
                try:
                    self.ipcA.sendFAR(targetProcess = sub['subscriber'], functionID = sub['fID_aggTrade'],
                                      functionParams = params, farrHandler = None)
                except Exception as e:
                    self.__logger(message = f"Paper Confirmed No-Trade Close Failed. symbol={symbol} openTS={opened} error={e}",
                                  logType = 'Error', color = 'light_red')
                    break
                self.__streamDiagnosticCount('market_verified_zero_publish_attempt', 'aggTrade')
                self.__streamDiagnosticCount('market_stream_publish_attempt', 'aggTrade')
                resolved.add(opened)
                sub['lastEarlyAggTradeCloseTS'] = opened
                self.__streamDiagnosticCount('market_confirmed_no_trade_sent', 'aggTrade')
                opened += 60
                while opened in resolved:
                    opened += 60
                sub['paperNoTradeNextTS'] = opened
        subscribers = [sub for sub in sd['subscriptions'] if sub.get('paperNoTradeToken') == state['token']]
        if subscribers:
            cutoff = min(sub['paperNoTradeNextTS'] for sub in subscribers)
            state['minutes'] = {ts: evidence for ts, evidence in state['minutes'].items() if cutoff <= ts}
            state['hasZero'] = bool(state['minutes'])
            state['required'] = {ts for ts in state['required']
                                 if any(ts not in sub['paperNoTradeResolved'] for sub in subscribers)}
            for sub in subscribers:
                sub['paperNoTradeResolved'] = {ts for ts in sub['paperNoTradeResolved']
                                              if cutoff <= ts or ts in state['required']
                                              or (active is not None and ts == active[0])}

    def __generateInternalStreamMessages(self):
        #[1]: Instances
        t_current = time.time()
        if self.__isg_last_check is not None and t_current < self.__isg_last_check+1:
            return
        self.__isg_last_check = t_current
        t_current_s = int(t_current)
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp
        interval_1min_current = func_gnitt(intervalID = KLINTERVAL, timestamp = t_current_s, mrktReg = None, nTicks = 0)
        provisionalPrepared = 0

        #[2]: Minute Closures Are Local Work; Pending REST Requests Must Not Stall Them.
        for symbol, sd_symbol in self.__binance_TWM_StreamingData.items():
            if sd_symbol.get('paperNoTrade', {}).get('hasZero', False):
                sd_symbol['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['aggTrade']
            # A Matching Exchange-Closed Kline Confirms The Minute Boundary And Volumes.
            # Only Explicit Paper Subscribers Receive This Snapshot; Storage Keeps Its
            # Existing ID-Continuous Finalization Path And The Mutable Original.
            trades = sd_symbol['aggTrades']
            trade_interval = trades['lastInterval']
            kline = sd_symbol['klines'].get('lastExchangeClosed')
            if (trade_interval is not None and not trade_interval[ATINDEX_CLOSED]
                    and t_current >= trade_interval[ATINDEX_CLOSETIME]+1+_BINANCE_TWM_AGGTRADECLOSEGRACE_S
                    and not trades['waitingFetch'] and not trades['buffer']
                    and trades.get('paperClosedTimestamp') != trade_interval[ATINDEX_OPENTIME]
                    and kline is not None and kline[KLINDEX_CLOSED]
                    and kline[KLINDEX_OPENTIME] == trade_interval[ATINDEX_OPENTIME]
                    and kline[KLINDEX_SOURCE] == FORMATTEDDATATYPE_STREAMED
                    and time.monotonic()-sd_symbol['klines'].get('lastExchangeClosedReceived', float('inf')) >= _BINANCE_TWM_AGGTRADECLOSEGRACE_S
                    and any(sub.get('earlyAggTradeClose', False) for sub in sd_symbol['subscriptions'])):
                totals = sd_symbol['klines'].get('lastExchangeClosedTotals')
                if totals is None:
                    qp, vp = sd_symbol['quantityPrecision'], sd_symbol['quotePrecision']
                    totals = (round(kline[KLINDEX_VOLBASETAKERBUY], qp),
                              round(kline[KLINDEX_VOLBASE]-kline[KLINDEX_VOLBASETAKERBUY], qp),
                              round(kline[KLINDEX_VOLQUOTETAKERBUY], vp),
                              round(kline[KLINDEX_VOLQUOTE]-kline[KLINDEX_VOLQUOTETAKERBUY], vp))
                # AggTrade Accumulators Are Already Rounded At Every Real Trade.
                if (trade_interval[ATINDEX_QUANTITYBUY], trade_interval[ATINDEX_QUANTITYSELL],
                        trade_interval[ATINDEX_NOTIONALBUY], trade_interval[ATINDEX_NOTIONALSELL]) == totals:
                    snapshot = list(trade_interval)
                    snapshot[ATINDEX_CLOSED] = True
                    provisionalPrepared += 1
                    trades['paperClose'] = tuple(snapshot)
                    trades['paperClosedTimestamp'] = snapshot[ATINDEX_OPENTIME]
                    trades['paperCloseSnapshot'] = tuple(snapshot)
                    sd_symbol['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['aggTrade']

            sd_metrics = sd_symbol['metrics']
            li = sd_metrics['lastInterval']
            if li is not None and li[METRICINDEX_CLOSETIME] < t_current_s:
                li = tuple(li)
                bucket_end = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = li[0], mrktReg = None, nTicks = 1)-1
                for offset in (0, 1):
                    opened = func_gnitt(intervalID = KLINTERVAL, timestamp = li[0], mrktReg = None, nTicks = offset)
                    closed = func_gnitt(intervalID = KLINTERVAL, timestamp = opened, mrktReg = None, nTicks = 1)-1
                    values = li[2:5] if opened <= bucket_end else (None, None, None)
                    _, _, updated = self.__processInternalStreamMessages_Metric(
                        streamData = {'e': 'metric', 'E': opened, 'a': closed, 's': symbol,
                                      'o': values[0], 'v': values[1], 'r': values[2], 'x': offset == 0},
                        ignoreFetchWaitCheck = True)
                    if updated:
                        sd_symbol['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS['metric']
                    if opened == bucket_end+1:
                        sd_metrics['pollingStandBy'] = (opened, closed)

            if sd_metrics['waitingFetch']:
                continue
            retry = sd_metrics.get('pollingRetry')
            if retry is not None and retry[1] <= 3 and retry[2] <= t_current:
                bucket = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = interval_1min_current, mrktReg = None, nTicks = 0)
                if bucket == retry[0]:
                    self.__addFetchRequest(symbol = symbol, target = 'metric', cause = 'poll',
                                           requestParams = {'requestID': None, 'fetchTargetRangeType': 'timestamp',
                                                            'fetchTargetRanges': [(interval_1min_current, interval_1min_current+59)]})
                    sd_metrics['waitingFetch'] = True
                    self.__recordMetricRESTEvidence(symbol, 'poll', bucket, 'retry_started',
                                                    f"poll_attempt={retry[1]+1} scheduled_at={round(retry[2], 3)} overdue={round(t_current-retry[2], 3)}")
                    continue
                sd_metrics['pollingRetry'] = None
            li = sd_metrics['lastInterval']
            if li is None:
                self.__addFetchRequest(symbol = symbol, target = 'metric', cause = 'poll',
                                       requestParams = {'requestID': None, 'fetchTargetRangeType': 'timestamp',
                                                        'fetchTargetRanges': [(interval_1min_current, interval_1min_current+59)]})
                sd_metrics['waitingFetch'] = True
                continue
            standby = sd_metrics['pollingStandBy']
            if standby and standby[0]+3 < t_current_s:
                self.__addFetchRequest(symbol = symbol, target = 'metric', cause = 'poll',
                                       requestParams = {'requestID': None, 'fetchTargetRangeType': 'timestamp',
                                                        'fetchTargetRanges': [standby]})
                sd_metrics['waitingFetch'] = True
                sd_metrics['pollingStandBy'] = None

        if provisionalPrepared:
            self.__streamDiagnosticCount('market_provisional_close_prepared', 'aggTrade', provisionalPrepared)

    def __processTWMStreamMessages(self):
        #[1]: Instances
        conns        = self.__binance_TWM_Connections
        func_im      = self.__processTWMStreamMessages_InterpretMessage
        sds          = self.__binance_TWM_StreamingData
        ipca_sendFAR = self.ipcA.sendFAR
        recordDiagnostics = _diagnosticsEnabled()
        self.__diagnosticStreamMode = recordDiagnostics
        publishedByType = {} if recordDiagnostics else None

        #[1]: Messages Interpretation
        count_limit = 1000
        for conn in conns.values():
            count           = 0
            conn_buffer     = conn['buffer']
            if recordDiagnostics and conn_buffer:
                countdown = conn.get('_diagnosticDrainCountdown', 0)
                if countdown <= 0:
                    conn['_diagnosticDrainCountdown'] = 15
                    _diagnostic('stream_queue_depth', len(conn_buffer), stage = 'market')
                    data = conn_buffer[0].get('data')
                    if isinstance(data, dict):
                        stage = {'continuous_kline': 'kline', 'depthUpdate': 'depth', 'aggTrade': 'aggTrade'}.get(data.get('e'))
                        stamp = data.get('E')
                        if stage is not None and type(stamp) in (int, float) and math.isfinite(stamp):
                            _diagnostic('stream_receive_lag_ms', max(0, time.time()*1000-stamp), stage = stage)
                else:
                    conn['_diagnosticDrainCountdown'] = countdown-1
            conn_buffer_pop = conn_buffer.popleft
            while count < count_limit and conn_buffer:
                streamMessage = conn_buffer_pop()
                func_im(connection = conn, streamMessage = streamMessage)
                count += 1

        #[2]: Announcements
        t_current_ns = time.perf_counter_ns()
        if recordDiagnostics:
            deadline = getattr(self, '_BinanceAPIManager__diagnosticStreamFlush_ns', None)
            if deadline is None:
                self.__diagnosticStreamFlush_ns = t_current_ns+60000000000
            elif t_current_ns >= deadline:
                self.__flushStreamDiagnostics(t_current_ns)
        for symbol in sds:
            sd = sds[symbol]
            #[2-1]: Updates & Last Announced Check
            if not (sd['updatedTypes'] and 100e6 <= t_current_ns-sd['lastAnnounced_ns']): 
                continue

            #[2-2]: Instances
            uTypes = sd['updatedTypes']
            timingPhase = sd.get('paperTimingPhase')
            if timingPhase is None:
                timingPhase = sd['paperTimingPhase'] = sum(symbol.encode('utf-8')) % 5
            for dataType, meta in _BINANCE_TWM_ANNOUNCE_META.items():
                if not (uTypes & _BINANCE_TWM_STREAMDATATYPE_FLAGS[meta['flag']]):
                    continue
                sd_container = sd[meta['container']][meta['container']]
                publishAttempts = 0
                for ts in sorted(sd_container):
                    item        = sd_container[ts]
                    far_fParams = {'symbol':         symbol, 
                                   meta['paramKey']: item}
                    sampledClose = item[meta['closedIdx']] and ts % 300 == timingPhase*60
                    for sub in sd['subscriptions']:
                        fID = sub[meta['fID']]
                        if fID is None:                                       continue
                        if sub['closedOnly'] and not item[meta['closedIdx']]: continue
                        params = far_fParams
                        if sampledClose and (sub.get('paperTiming', False) or recordDiagnostics and sub['subscriber'].startswith('ANALYZER')):
                            params = _sampledStreamParams(far_fParams, sub, symbol, ts, timingPhase, dataType, recordDiagnostics = recordDiagnostics)
                        ipca_sendFAR(targetProcess  = sub['subscriber'],
                                     functionID     = fID,
                                     functionParams = params,
                                     farrHandler    = None)
                        if recordDiagnostics:
                            publishAttempts += 1
                        if dataType == 'aggTrade':
                            self.__recordPaperAggTradeClose(sd, sub, item)
                if dataType == 'aggTrade':
                    early = sd['aggTrades'].pop('paperClose', None)
                    active = sd['aggTrades']['lastInterval']
                    if early is not None and active is not None and active[0] == early[0] and not active[ATINDEX_CLOSED]:
                        for sub in sd['subscriptions']:
                            if not sub.get('earlyAggTradeClose', False) or sub.get('lastEarlyAggTradeCloseTS') == early[0]:
                                continue
                            fID = sub[meta['fID']]
                            if fID is None:
                                continue
                            params = {'symbol': symbol, 'aggTrade': early, 'paperEarlyClose': True}
                            if early[0] % 300 == timingPhase*60 and (sub.get('paperTiming', False) or recordDiagnostics and sub['subscriber'].startswith('ANALYZER')):
                                params = _sampledStreamParams(params, sub, symbol, early[0], timingPhase, 'aggTrade', recordDiagnostics = recordDiagnostics)
                            ipca_sendFAR(targetProcess = sub['subscriber'], functionID = fID,
                                         functionParams = params, farrHandler = None)
                            if recordDiagnostics:
                                publishAttempts += 1
                            sub['lastEarlyAggTradeCloseTS'] = early[0]
                            self.__recordPaperAggTradeClose(sd, sub, early)
                    self.__announcePaperNoTrade(symbol, sd, timingPhase)
                if recordDiagnostics and publishAttempts:
                    publishedByType[dataType] = publishedByType.get(dataType, 0)+publishAttempts
                sd_container.clear()
                

            #[2-7]: Announcement Control
            sd['updatedTypes']     = 0b0000
            sd['lastAnnounced_ns'] = t_current_ns
        if publishedByType:
            for dataType, amount in publishedByType.items():
                self.__streamDiagnosticCount('market_stream_publish_attempt', dataType, amount)
    
    def __processTWMStreamMessages_InterpretMessage(self, connection, streamMessage):
        #[1]: Message Contents
        sm_data = streamMessage.get('data', None)
        sm_e    = streamMessage.get('e',    None)

        #[2]: Expected stream content
        if sm_data is not None:
            sm_data_event = sm_data.get('e', None)
            #[2-1]: Expected Data Type Received
            if sm_data_event in self.__binance_TWM_StreamHandlers:
                #[2-1-1]: Process Attempt
                if sm_data_event == _BINANCE_TWM_STREAMDATATYPE_KLINE:
                    self.__observePaperNoTrade(connection, sm_data, sm_data_event)
                symbol, dType, raiseUFlag = self.__binance_TWM_StreamHandlers[sm_data_event](streamData = sm_data)
                if symbol is None:
                    sd_observed = self.__binance_TWM_StreamingData.get(sm_data.get('ps', sm_data.get('s')))
                    if sd_observed is not None and 'paperNoTrade' in sd_observed:
                        sd_observed['paperNoTrade']['warmup'] = True
                    return
                sd = self.__binance_TWM_StreamingData[symbol]
                #[2-1-2]: Update Flag Raise
                if raiseUFlag:
                    sd['updatedTypes'] |= _BINANCE_TWM_STREAMDATATYPE_FLAGS[sm_data_event]
                #[2-1-3]: Expired Connection CheckList Update
                if sd['connectionID_EXPIRED'] is not None and sd['connectionID_MAIN'] == connection['connectionID']:
                    tcl        = self.__binance_TWM_Connections[sd['connectionID_EXPIRED']]['terminationCheckList']
                    identifier = (symbol, dType)
                    if identifier in tcl: tcl.remove(identifier)
                #[2-1-4]: Exit Function
                return

            #[2-2]: Unexpected Data Type Received
            #---[2-2-1]: Logger
            self.__logger(message = f"Unexpected Stream Message Detected from Stream '{streamMessage['stream']}'\n * Stream Contents: {streamMessage}", 
                          logType = 'Warning', 
                          color   = 'light_red')
            #---[2-2-2]: Exit Function
            return

        #[3]: Unexpected stream content. Stream may return 'Queue overflow. Message not filled' error, not anymore sending any stream data. In this case, restart all of the existing connections
        if sm_e == 'error':
            _incident('stream_manager_failure', stage = 'market')
            _diagnostic('stream_manager_restart_triggers', stage = 'market', reason = 'stream_error')
            #[3-1]: Overflow Occurred
            if streamMessage['m'] == f'Message queue size {self.__binance_TWM._max_queue_size} exceeded maximum {self.__binance_TWM._max_queue_size}':
                self.__binance_TWM_Restart = 'OVERFLOW'
            #[3-2]: Other Unexpected
            else: 
                self.__logger(message = f"An Unexpected Error Received From The TWM, The Connection Symbols Will Be Regenerated.\n * '{streamMessage['m']}'", 
                              logType = 'Warning', 
                              color   = 'light_red')
                self.__binance_TWM_Restart = 'UNEXPECTEDERROR'
            #[3-3]: Exit Function
            return
            
        #[4]: Unexpected stream content, unregistered case
        self.__logger(message = f"An Unexpected Content Received From WebSocket Streams, User Attention Advised!\n * Stream Contents: {streamMessage}", 
                      logType = 'Warning', 
                      color   = 'light_red')
    
    """
    streamContents = {'stream': 'dogeusdt_perpetual@continuousKline_6h', 
                      'data': {'e': 'continuous_kline', 
                               'E': 1710435281932, 
                               'ps': 'DOGEUSDT', 
                               'ct': 'PERPETUAL', 
                               'k': {'t': 1710417600000,       (= open time)
                                     'T': 1710439199999,       (= close time)
                                     'i': '6h',                (= interval)
                                     'f': 4178342826779,       (= first trade ID)
                                     'L': 4180732271887,       (= last trade ID)
                                     'o': '0.183200',          (= open price)
                                     'c': '0.177400',          (= close price)
                                     'h': '0.189640',          (= high price)
                                     'l': '0.169680',          (= low price)
                                     'v': '6756780082',        (= base asset volume)
                                     'n': 2277398,             (= number of trades)
                                     'x': False,               (= is this kline closed?)
                                     'q': '1211112589.376870', (= quote asset volume)
                                     'V': '3192382498',        (= taker buy base asset volume)
                                     'Q': '572467775.510730',  (= takey buy quote asset volume)
                                     'B': '0'}}}               (= ignore)
    """ #Expand to check a kline stream data example
    def __processTWMStreamMessages_Kline(self, streamData):
        #[1]: Process Attempt
        try:
            #[1-1]: Data Read
            sData_symbol    = streamData['ps']
            sData_eventTime = streamData['E']
            sData_kline     = streamData['k']
            kl_openTS     = int(sData_kline['t']/1000) #Kline OpenTS
            kl_closeTS    = int(sData_kline['T']/1000) #Kline CloseTS
            kl_openPrice  = float(sData_kline['o'])    #Open  Price
            kl_highPrice  = float(sData_kline['h'])    #High  Price
            kl_lowPrice   = float(sData_kline['l'])    #Low   Price
            kl_closePrice = float(sData_kline['c'])    #Close Price
            kl_nTrades    = int(sData_kline['n'])      #nTrades
            kl_volBase    = float(sData_kline['v'])    #Base  Asset Volume
            kl_volQuote   = float(sData_kline['q'])    #Quote Asset Volume
            kl_volBaseTB  = float(sData_kline['V'])    #Base  Asset Volume - Taker Buy
            kl_volQuoteTB = float(sData_kline['Q'])    #Quote Asset Volume - Taker Buy
            kl_closed     = sData_kline['x']

            #[1-2]: Instances & Continuity Check
            sd_symbol = self.__binance_TWM_StreamingData.get(sData_symbol, None)
            if sd_symbol is None: return (None, None, False)
            sd_klines  = sd_symbol['klines']
            sd_ls      = sd_klines['lastStream']
            ftr        = None
            func_gnitt = auxiliaries.getNextIntervalTickTimestamp
            if sd_ls is not None:
                eventTime_prev, kl_openTS_prev, kl_closed_prev = sd_ls

                #[1-2-1]: Event Time Check
                if sData_eventTime <= eventTime_prev:
                    if sData_eventTime == eventTime_prev:
                        self.__streamDiagnosticCount('market_duplicate', 'kline')
                    else:
                        _diagnostic('market_reordered', symbol = sData_symbol, stage = 'kline')
                    return (sData_symbol, 'kline', False)
                
                #[1-2-2]: Kline Open TS Check
                #---[1-2-2-1]: OpenTS_new < OpenTS_prev -> Ignore
                if kl_openTS < kl_openTS_prev:
                    _diagnostic('market_reordered', symbol = sData_symbol, stage = 'kline')
                    return (sData_symbol, 'kline', False)
                
                #---[1-2-2-2]: OpenTS_prev == OpenTS_new -> Check Closed
                elif kl_openTS_prev == kl_openTS:
                    #[1-2-2-2-1]: Same Timestamp, But Already Closed -> Ignore
                    if kl_closed_prev:
                        return (sData_symbol, 'kline', False)

                #---[1-2-2-3]: OpenTS_prev < OpenTS_new -> Check Closed & Next Expected Interval
                elif kl_openTS_prev < kl_openTS:
                    #[1-2-2-3-1]: Future Timestamp, And Previous Closed. Check Next Expected
                    if kl_closed_prev:
                        kl_openTS_expected = func_gnitt(intervalID = KLINTERVAL, 
                                                        timestamp  = kl_openTS_prev,
                                                        mrktReg    = None, 
                                                        nTicks     = 1)
                        #[1-2-2-3-1]: Next Timestamp Is Not The Expected -> Request Fetch
                        if kl_openTS_expected != kl_openTS:
                            ftr = (kl_openTS_expected, kl_openTS-1)
                    #---[1-2-2-3-2]: Future Timestamp, And Previous Still Open -> Request Fetch
                    else:
                        ftr = (kl_openTS_prev, kl_openTS-1)

            #[1-3]: If Need Fetch, Request It
            if ftr is not None:
                reqParams = {'requestID':            None,
                             'fetchTargetRangeType': 'timestamp',
                             'fetchTargetRanges':    [ftr,]}
                self.__addFetchRequest(symbol        = sData_symbol, 
                                       target        = 'kline', 
                                       cause         = 'stream', 
                                       requestParams = reqParams)
                sd_klines['waitingFetch'] = True

            #[1-4]: Base Data Formatting
            kl_base = (kl_openTS,
                       kl_closeTS,
                       kl_openPrice,
                       kl_highPrice,
                       kl_lowPrice,
                       kl_closePrice,
                       kl_nTrades,
                       kl_volBase,
                       kl_volQuote,
                       kl_volBaseTB,
                       kl_volQuoteTB,
                       kl_closed,
                       FORMATTEDDATATYPE_STREAMED)
            if kl_closed:
                sd_klines['lastExchangeClosed'] = kl_base
                sd_klines['lastExchangeClosedReceived'] = time.monotonic()
                qp, vp = sd_symbol['quantityPrecision'], sd_symbol['quotePrecision']
                sd_klines['lastExchangeClosedTotals'] = (round(kl_volBaseTB, qp), round(kl_volBase-kl_volBaseTB, qp),
                                                         round(kl_volQuoteTB, vp), round(kl_volQuote-kl_volQuoteTB, vp))
            
            #[1-5]: Data Formatting & Data Update
            #---[1-5-1]: If Waiting Fetch, Add Base Data To Buffer
            if sd_klines['waitingFetch']:
                sd_klines['buffer'].append(kl_base)

            #---[1-5-2]: Continuous Case, Update Klines
            else:
                #[1-5-2-1]: Collect Base Data
                kls_base = list(sd_klines['buffer'])+[kl_base,]

                #[1-5-2-2]: Process Base Data
                sd_klines_klines = sd_klines['klines']
                lastInterval     = sd_klines['lastInterval']
                for kl_base in kls_base:
                    #[1-5-2-2-1]: Unpack Base Data
                    (kl_openTS,
                     kl_closeTS,
                     kl_openPrice,
                     kl_highPrice,
                     kl_lowPrice,
                     kl_closePrice,
                     kl_nTrades,
                     kl_volBase,
                     kl_volQuote,
                     kl_volBaseTB,
                     kl_volQuoteTB,
                     kl_closed,
                     kl_source) = kl_base
                    db_intervalTS = kl_openTS
                    
                    #[1-5-2-2-2]: Interval Conditions Check
                    #---[1-5-2-2-3-1]: Interval Reversal Check (This Should Not Happen, But Placed Here For Possible Debugging In Case Of A System Logic Flow Failure)
                    if (lastInterval is not None) and (db_intervalTS < lastInterval[KLINDEX_OPENTIME]):
                        self.__logger(message = (f"A Future Interval Timestamp Detected During Kline Stream Handling. This Means A System Logic Failure. Developer Attention Advised.\n"
                                                 f" * Stream Data:                 {streamData}\n"
                                                 f" * Current  Interval Timestamp: {db_intervalTS}\n"
                                                 f" * Previous Interval Timestamp: {lastInterval[KLINDEX_OPENTIME]}"
                                                ),
                                      logType = 'Warning', 
                                      color   = 'light_red')
                        return (sData_symbol, 'kline', False)
                    #---[1-5-2-2-3-2]: Expected Cases
                    ic_newInterval = (lastInterval is None) or (lastInterval[KLINDEX_OPENTIME] < db_intervalTS)
                    
                    #[1-5-2-2-4]: On New Interval
                    if ic_newInterval:
                        #[1-5-2-2-4-1]: Expired Previous Interval Closing & Gap Filling
                        if lastInterval is not None:
                            li_openTS = lastInterval[KLINDEX_OPENTIME]

                            #[1-5-2-2-4-1-1]: Record The Last Interval As Closed And Save To The Announcement Buffer (If It Is Not Yet Closed)
                            if not lastInterval[KLINDEX_CLOSED]:
                                lastInterval[KLINDEX_CLOSED] = True
                                sd_klines_klines[li_openTS] = tuple(lastInterval)

                            #[1-5-2-2-4-1-2]: Fill In Any Gaps With Dummy Klines Data
                            di_openTS = func_gnitt(intervalID = KLINTERVAL, timestamp = li_openTS, mrktReg = None, nTicks = 1)
                            while di_openTS < db_intervalTS:
                                di_openTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = di_openTS, mrktReg = None, nTicks = 1)
                                dummyInterval = (di_openTS,               #[0]:  openTS
                                                 di_openTS_next-1,        #[1]:  closeTS
                                                 None,                    #[2]:  openPrice
                                                 None,                    #[3]:  highPrice
                                                 None,                    #[4]:  lowPrice
                                                 None,                    #[5]:  closePrice
                                                 None,                    #[6]:  nTrades
                                                 None,                    #[7]:  volBase
                                                 None,                    #[8]:  volQuote
                                                 None,                    #[9]:  volBase  - Taker Buy
                                                 None,                    #[10]: volQuote - Taker Buy
                                                 True,                    #[11]: closed
                                                 FORMATTEDDATATYPE_DUMMY) #[12]: klineType
                                sd_klines_klines[di_openTS] = dummyInterval
                                di_openTS = di_openTS_next

                    #[1-5-2-2-5]: New Interval
                    lastInterval = [kl_openTS,     #[0]:  openTS
                                    kl_closeTS,    #[1]:  closeTS
                                    kl_openPrice,  #[2]:  openPrice
                                    kl_highPrice,  #[3]:  highPrice
                                    kl_lowPrice,   #[4]:  lowPrice
                                    kl_closePrice, #[5]:  closePrice
                                    kl_nTrades,    #[6]:  nTrades
                                    kl_volBase,    #[7]:  volBase
                                    kl_volQuote,   #[8]:  volQuote
                                    kl_volBaseTB,  #[9]:  volBase  - Taker Buy
                                    kl_volQuoteTB, #[10]: volQuote - Taker Buy
                                    kl_closed,     #[11]: closed
                                    kl_source]     #[12]: klineType
                    sd_klines['lastInterval'] = lastInterval

                    #[1-5-2-2-6]: Interval Tuplization & Announcement Buffer Update
                    sd_klines_klines[kl_openTS] = tuple(lastInterval)
                    
                #[1-5-2-3]: Clear Buffer
                sd_klines['buffer'].clear()

            #[1-6]: Save The Last Stream
            sd_klines['lastStream'] = (sData_eventTime, kl_openTS, kl_closed)

            #[1-7]: Identifier Return
            if sd_klines['waitingFetch']: return (sData_symbol, 'kline', False)
            else:                         return (sData_symbol, 'kline', True)

        #[2]: Exception Handling
        except Exception as e:
            self.__logger(message = (f"Unexpected Error Occurred While Attempting To Process Kline Stream Data\n"
                                     f" * Stream Data:    {streamData}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')
            return (None, None, False)
    
    """
    streamContents = {'stream': 'dogeusdt@depth', 
                      'data': {"e": "depthUpdate",              // Event type
                               "E": 1771948238192,              // Event time
                               "T": 1771948238186,              // Transaction time 
                               "s": "BTCUSDT",                  // Symbol
                               "U": 157,                        // First update ID in event
                               "u": 160,                        // Final update ID in event
                               "pu": 149,                       // Final update ID in last stream(ie `u` in last stream)
                               "b": [["0.0024", "10"],  [...]], // Bids to be updated (List of (<Price Level to be updated>, <Quantity>))
                               "a": [["0.0026", "100"], [...]]} // Asks to be updated (List of (<Price Level to be updated>, <Quantity>))
                              }

    SYSTEM: fetchedDepth_formatted[n] = ([0]:  openTS,
                                         [1]:  closeTS,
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

    """ #Expand to check an orderbook stream data example
    def __processTWMStreamMessages_DepthUpdate(self, streamData):
        #[1]: Process Attempt
        try:
            if any(key not in streamData for key in ('T', 's', 'U', 'u', 'pu', 'b', 'a')):
                self.__logger(message = f"Missing Depth Stream Field. Stream Ignored For Recovery. Data: {streamData}", logType = 'Warning', color = 'light_magenta')
                return (streamData.get('s'), 'depth', False)
            #[1-1]: Data Read
            sData_transactionTime     = float(streamData['T']/1000) #Transaction Time
            sData_transactionTime_int = int(sData_transactionTime)
            sData_symbol              = streamData['s']             #Symbol
            sData_firstUID            = streamData['U']             #First update ID in event
            sData_finalUID            = streamData['u']             #Final update ID in event
            sData_finalUID_lastStream = streamData['pu']            #Final update ID in last stream(ie `u` in last stream)
            sData_bids                = streamData['b']             #Bids to be updated (List of (<Price Level to be updated>, <Quantity>))
            sData_asks                = streamData['a']             #Asks to be updated (List of (<Price Level to be updated>, <Quantity>))

            #[1-2]: Instances & Continuity Check
            sd_symbol = self.__binance_TWM_StreamingData.get(sData_symbol, None)
            if sd_symbol is None: return (None, None, False)
            sd_quotePrecision = sd_symbol['quotePrecision']
            sd_pricePrecision = sd_symbol['pricePrecision']
            sd_depths         = sd_symbol['depths']
            sd_ls             = sd_depths['lastStream']
            needFetch         = None
            func_gnitt        = auxiliaries.getNextIntervalTickTimestamp
            #---[1-2-1]: This Is The Very First Stream
            if sd_ls is None:
                needFetch = True
            else:
                sData_finalUID_prev = sd_ls
                #[1-2-2-1]: The Final Expeceted UID Of The Previous Stream Is Before The Final UID Of The Last Stream. Ignore.
                if sData_finalUID_lastStream < sData_finalUID_prev:
                    if sData_finalUID == sData_finalUID_prev:
                        self.__streamDiagnosticCount('market_duplicate', 'depth')
                    else:
                        _diagnostic('market_reordered', symbol = sData_symbol, stage = 'depth')
                    return (sData_symbol, 'depth', False)
                
                #[1-2-2-2]: The Final Expeceted UID Of The Previous Stream Is After The Final UID Of The Last Stream. Fetch.
                elif sData_finalUID_prev < sData_finalUID_lastStream:
                    needFetch = True

            #[1-3]: If Need Fetch, Request It
            if needFetch and not sd_depths['waitingFetch']:
                reqParams = {'requestID':            None,
                             'fetchTargetRangeType': 'snapshot',
                             'fetchTargetRanges':    []}
                self.__addFetchRequest(symbol        = sData_symbol, 
                                       target        = 'depth',
                                       cause         = 'stream',
                                       requestParams = reqParams)
                sd_depths['waitingFetch'] = True
                
            #[1-4]: Base Data Formatting
            intervalTS_this = func_gnitt(intervalID = KLINTERVAL, timestamp = sData_transactionTime_int, mrktReg = None, nTicks = 0)
            depth_base = (intervalTS_this,
                          sData_firstUID,
                          sData_finalUID,
                          sData_finalUID_lastStream,
                          sData_bids,
                          sData_asks)
            
            #---[1-4-1]: If Waiting Fetch, Add Base Data To Buffer
            if sd_depths['waitingFetch']:
                sd_depths['buffer'].append(depth_base)

            #---[1-4-2]: Continuous Case, Update Intervalized Depths
            else:
                #[1-4-2-1]: Collect Base Data
                depths_base = list(sd_depths['buffer'])+[depth_base,] if sd_depths['buffer'] else (depth_base,)

                #[1-4-2-2]: Process Base Data
                sd_depths_depths = sd_depths['depths']
                lastInterval     = sd_depths['lastInterval']
                dMap_bids        = sd_depths['dMap_bids']
                dMap_asks        = sd_depths['dMap_asks']
                func_normalizePrice = self.__normalizeDepthPrice
                for depth_base in depths_base:
                    #[1-4-2-2-1]: Unpack Base Data
                    (db_intervalTS, 
                     db_firstUID, 
                     db_finalUID, 
                     db_finalUID_lastStream,
                     db_bids,
                     db_asks) = depth_base

                    #[1-4-2-2-2]: Depth Map Update
                    dMap_bids_plMax = sd_depths['dMap_bids_plMax']
                    dMap_asks_plMin = sd_depths['dMap_asks_plMin']
                    dMap_bids_plMax_recompute = False
                    dMap_asks_plMin_recompute = False
                    for pl_str, qt_str in db_bids:
                        pl_str = func_normalizePrice(pl_str)
                        pl, qt = float(pl_str), float(qt_str)
                        if qt == 0.0:
                            if pl_str in dMap_bids:
                                del dMap_bids[pl_str]
                                dMap_bids_plMax_recompute = dMap_bids_plMax_recompute or (pl == dMap_bids_plMax)
                        else:
                            dMap_bids[pl_str] = qt
                            if dMap_bids_plMax is None or dMap_bids_plMax < pl:
                                dMap_bids_plMax           = pl
                                dMap_bids_plMax_recompute = False
                    for pl_str, qt_str in db_asks:
                        pl_str = func_normalizePrice(pl_str)
                        pl, qt = float(pl_str), float(qt_str)
                        if qt == 0.0: 
                            if pl_str in dMap_asks:
                                del dMap_asks[pl_str]
                                dMap_asks_plMin_recompute = dMap_asks_plMin_recompute or (pl == dMap_asks_plMin)
                        else:
                            dMap_asks[pl_str] = qt
                            if dMap_asks_plMin is None or pl < dMap_asks_plMin:
                                dMap_asks_plMin           = pl
                                dMap_asks_plMin_recompute = False
                    if dMap_bids_plMax_recompute:
                        if dMap_bids: dMap_bids_plMax = max(float(pl_str) for pl_str in dMap_bids)
                        else:         dMap_bids_plMax = None
                    if dMap_asks_plMin_recompute:
                        if dMap_asks: dMap_asks_plMin = min(float(pl_str) for pl_str in dMap_asks)
                        else:         dMap_asks_plMin = None
                    sd_depths['dMap_bids_plMax'] = dMap_bids_plMax
                    sd_depths['dMap_asks_plMin'] = dMap_asks_plMin

                    #[1-4-2-2-3]: Interval Conditions Check
                    #---[1-4-2-2-3-1]: Interval Reversal Check (This Should Not Happen, But Placed Here For Possible Debugging In Case Of A System Logic Flow Failure)
                    if (lastInterval is not None) and (db_intervalTS < lastInterval[DEPTHINDEX_OPENTIME]):
                        self.__logger(message = (f"A Future Interval Timestamp Detected During Depth Stream Intervalization. This Means A System Logic Failure. Developer Attention Advised.\n"
                                                 f" * Stream Data:                 {streamData}\n"
                                                 f" * Current  Interval Timestamp: {db_intervalTS}\n"
                                                 f" * Previous Interval Timestamp: {lastInterval[DEPTHINDEX_OPENTIME]}"
                                                ),
                                      logType = 'Warning', 
                                      color   = 'light_red')
                        return (sData_symbol, 'depth', False)
                    #---[1-4-2-2-3-2]: Expected Cases
                    t_current_ns   = time.perf_counter_ns()
                    ic_newInterval = (lastInterval is None) or (lastInterval[DEPTHINDEX_OPENTIME] < db_intervalTS)
                    ic_newSnapShot = 1e9 < t_current_ns-sd_depths['lastIntervalSnap']
                    
                    #[1-4-2-2-4]: Interval Snapshotting
                    if ic_newInterval or ic_newSnapShot:
                        #[1-4-2-2-4-1]: Expired Previous Interval Closing & Gap Filling
                        if ic_newInterval and lastInterval is not None:
                            li_openTS = lastInterval[DEPTHINDEX_OPENTIME]

                            #[1-4-2-2-4-1-1]: Record The Last Interval As Closed And Save To The Announcement Buffer (If It Is Not Yet Closed)
                            if not lastInterval[DEPTHINDEX_CLOSED]:
                                lastInterval[DEPTHINDEX_CLOSED] = True
                                sd_depths_depths[li_openTS] = tuple(lastInterval)

                            #[1-4-2-2-4-1-2]: Fill In Any Gaps With Dummy Depths Interval Data
                            di_openTS = func_gnitt(intervalID = KLINTERVAL, timestamp = li_openTS, mrktReg = None, nTicks = 1)
                            while di_openTS < db_intervalTS:
                                di_openTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = di_openTS, mrktReg = None, nTicks = 1)
                                dummyInterval = (di_openTS,              #[0]:  openTS
                                                 di_openTS_next-1,       #[1]:  closeTS
                                                 None,                   #[2]:  bids5
                                                 None,                   #[3]:  bids4
                                                 None,                   #[4]:  bids3
                                                 None,                   #[5]:  bids2
                                                 None,                   #[6]:  bids1
                                                 None,                   #[7]:  bids0
                                                 None,                   #[8]:  asks0
                                                 None,                   #[9]:  asks1
                                                 None,                   #[10]: asks2
                                                 None,                   #[11]: asks3
                                                 None,                   #[12]: asks4
                                                 None,                   #[13]: asks5
                                                 True,                   #[14]: closed
                                                 FORMATTEDDATATYPE_DUMMY #[15]: depthType
                                                )
                                sd_depths_depths[di_openTS] = dummyInterval
                                di_openTS = di_openTS_next

                        #[1-4-2-2-4-2]: Interval Setup
                        if ic_newInterval:
                            db_intervalTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = db_intervalTS, mrktReg = None, nTicks = 1)
                            lastInterval = [db_intervalTS,             #[0]:  openTS
                                            db_intervalTS_next-1,      #[1]:  closeTS
                                            0,                         #[2]:  bids5
                                            0,                         #[3]:  bids4
                                            0,                         #[4]:  bids3
                                            0,                         #[5]:  bids2
                                            0,                         #[6]:  bids1
                                            0,                         #[7]:  bids0
                                            0,                         #[8]:  asks0
                                            0,                         #[9]:  asks1
                                            0,                         #[10]: asks2
                                            0,                         #[11]: asks3
                                            0,                         #[12]: asks4
                                            0,                         #[13]: asks5
                                            False,                     #[14]: closed
                                            FORMATTEDDATATYPE_STREAMED #[15]: depthType
                                           ]
                            sd_depths['lastInterval'] = lastInterval
                            if db_intervalTS < (sd_depths.get('recoveryUntilTS') or 0):
                                lastInterval[DEPTHINDEX_SOURCE] = FORMATTEDDATATYPE_INCOMPLETE
                        else:
                            lastInterval[DEPTHINDEX_BIDS0] = 0
                            lastInterval[DEPTHINDEX_BIDS1] = 0
                            lastInterval[DEPTHINDEX_BIDS2] = 0
                            lastInterval[DEPTHINDEX_BIDS3] = 0
                            lastInterval[DEPTHINDEX_BIDS4] = 0
                            lastInterval[DEPTHINDEX_BIDS5] = 0
                            lastInterval[DEPTHINDEX_ASKS0] = 0
                            lastInterval[DEPTHINDEX_ASKS1] = 0
                            lastInterval[DEPTHINDEX_ASKS2] = 0
                            lastInterval[DEPTHINDEX_ASKS3] = 0
                            lastInterval[DEPTHINDEX_ASKS4] = 0
                            lastInterval[DEPTHINDEX_ASKS5] = 0
                        
                        #[1-4-2-2-4-3]: Center Price
                        if dMap_bids_plMax is not None and dMap_asks_plMin is not None: centerPrice = round((dMap_asks_plMin+dMap_bids_plMax)/2, sd_pricePrecision)
                        else:
                            if   dMap_bids_plMax is not None: centerPrice = dMap_bids_plMax
                            elif dMap_asks_plMin is not None: centerPrice = dMap_asks_plMin
                            else:                             centerPrice = None

                        #[1-4-2-2-4-4]: Interval Snapshot Update
                        if centerPrice is not None:
                            for pl_str, qt in dMap_bids.items():
                                pl       = float(pl_str)
                                pdp      = (centerPrice-pl)/centerPrice
                                notional = round(qt*pl, sd_quotePrecision)
                                if   pdp <  0.000: continue
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS0]: lastInterval[DEPTHINDEX_BIDS0] = round(lastInterval[DEPTHINDEX_BIDS0] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS1]: lastInterval[DEPTHINDEX_BIDS1] = round(lastInterval[DEPTHINDEX_BIDS1] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS2]: lastInterval[DEPTHINDEX_BIDS2] = round(lastInterval[DEPTHINDEX_BIDS2] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS3]: lastInterval[DEPTHINDEX_BIDS3] = round(lastInterval[DEPTHINDEX_BIDS3] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS4]: lastInterval[DEPTHINDEX_BIDS4] = round(lastInterval[DEPTHINDEX_BIDS4] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_BID_THRESHOLDS[DEPTHINDEX_BIDS5]: lastInterval[DEPTHINDEX_BIDS5] = round(lastInterval[DEPTHINDEX_BIDS5] + notional, sd_quotePrecision)
                            for pl_str, qt in dMap_asks.items():
                                pl       = float(pl_str)
                                pdp      = (pl-centerPrice)/centerPrice
                                notional = round(qt*pl, sd_quotePrecision)
                                if   pdp <  0.000: continue
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS0]: lastInterval[DEPTHINDEX_ASKS0] = round(lastInterval[DEPTHINDEX_ASKS0] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS1]: lastInterval[DEPTHINDEX_ASKS1] = round(lastInterval[DEPTHINDEX_ASKS1] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS2]: lastInterval[DEPTHINDEX_ASKS2] = round(lastInterval[DEPTHINDEX_ASKS2] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS3]: lastInterval[DEPTHINDEX_ASKS3] = round(lastInterval[DEPTHINDEX_ASKS3] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS4]: lastInterval[DEPTHINDEX_ASKS4] = round(lastInterval[DEPTHINDEX_ASKS4] + notional, sd_quotePrecision)
                                elif pdp <= DEPTHBINS_ASK_THRESHOLDS[DEPTHINDEX_ASKS5]: lastInterval[DEPTHINDEX_ASKS5] = round(lastInterval[DEPTHINDEX_ASKS5] + notional, sd_quotePrecision)
                        sd_depths_depths[db_intervalTS] = tuple(lastInterval)

                        #[1-4-2-2-4-5]: Snapshot Timer Update
                        sd_depths['lastIntervalSnap'] = t_current_ns
                    
                #[1-4-2-3]: Clear Buffer
                sd_depths['buffer'].clear()

            #[1-5]: Save The Last Stream
            sd_depths['lastStream'] = sData_finalUID

            #[1-6]: Identifier Return
            if sd_depths['waitingFetch']: return (sData_symbol, 'depth', False)
            else:                         return (sData_symbol, 'depth', True)

        #[2]: Exception Handling
        except Exception as e:
            self.__logger(message = (f"Unexpected Error Occurred While Attempting To Process Depth Stream Data\n"
                                     f" * Stream Data:    {streamData}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')
            return (None, 'depth', False)
    
    """
    streamContents = {'stream': 'aaveusdt@aggTrade', 
                      'data': {'e': 'aggTrade',    // Event type
                               'E': 1747892844834, // Event time
                               'a': 294734871,     // Aggregate trade ID
                               's': 'AAVEUSDT',    // Symbol
                               'p': '253.430',     // Price
                               'q': '0.1',         // Quantity
                               'f': 659401458,     // First trade ID
                               'l': 659401458,     // Last trade ID
                               'T': 1747892844679, // Trade time
                               'm': False}         // Is the buyer the market maker?
    """ #Expand to check an aggTrade stream data example
    def __processTWMStreamMessages_AggTrade(self, streamData):
        #[1]: Process Attempt
        try:
            symbol = streamData.get('s')
            sd_symbol = self.__binance_TWM_StreamingData.get(symbol)
            state = sd_symbol['aggTrades'] if sd_symbol is not None else None
            if (not self.__isValidTradeIDRange(streamData.get('a'), streamData.get('f'), streamData.get('l'))
                    or 'p' not in streamData or 'q' not in streamData or 'm' not in streamData or 'T' not in streamData):
                if sd_symbol is not None and 'paperNoTrade' in sd_symbol:
                    sd_symbol['paperNoTrade']['warmup'] = True
                if state is not None and type(streamData.get('a')) is int and 0 <= streamData['a'] and not state['waitingFetch']:
                    firstID = state['lastStream']+1 if state['lastStream'] is not None else streamData['a']
                    if firstID <= streamData['a']:
                        self.__addFetchRequest(symbol = symbol, target = 'aggTrade', cause = 'stream',
                                               requestParams = {'requestID': None, 'fetchTargetRangeType': 'aggTID',
                                                                'fetchTargetRanges': [(firstID, streamData['a'])]})
                        state['waitingFetch'] = True
                self.__logger(message = f"Invalid AggTrade Fields Or ID Range. Stream Ignored For Recovery. Data: {streamData}", logType = 'Warning', color = 'light_magenta')
                return (symbol, 'aggTrade', False)
            #[1-1]: Data Read
            sData_aggTID        = streamData['a']             #Aggregate Trade ID
            sData_symbol        = streamData['s']             #Symbol
            sData_tradePrice    = float(streamData['p'])      #Trade Price
            sData_quantity      = float(streamData['q'])      #Quantity
            sData_maker         = streamData['m']             #Is the buyer the market maker?
            sData_firstTID      = streamData['f']             #First Trade ID
            sData_lastTID       = streamData['l']             #Last Trade ID
            sData_tradeTime     = float(streamData['T']/1000) #Trade Time (Originally in ms)
            sData_tradeTime_int = int(sData_tradeTime)

            #[1-2]: Instances & Continuity Check
            if sd_symbol is None: return (None, None, False)
            sd_aggTrades         = sd_symbol['aggTrades']
            sd_quantityPrecision = sd_symbol['quantityPrecision']
            sd_quotePrecision    = sd_symbol['quotePrecision']
            sd_ls                = sd_aggTrades['lastStream']
            fetchRequest         = None
            func_gnitt           = auxiliaries.getNextIntervalTickTimestamp
            #---[1-2-1]: This Is The Very First Stream
            if sd_ls is None:
                fetchRequest = ('timestampBeg_aggTIDEnd',
                                (func_gnitt(intervalID = KLINTERVAL, timestamp = sData_tradeTime_int, mrktReg = None, nTicks = 0),
                                 sData_aggTID-1))
                if sData_aggTID == 0:
                    fetchRequest = None
            #---[1-2-2]: Previous Stream Exists
            else:
                sData_aggTID_prev = sd_ls
                #[1-2-2-1]: The Aggregate TID Of This Stream Is Before The Expeceted. Ignore.
                if sData_aggTID < sData_aggTID_prev+1:
                    if sData_aggTID == sData_aggTID_prev:
                        self.__streamDiagnosticCount('market_duplicate', 'aggTrade')
                    else:
                        _diagnostic('market_reordered', symbol = sData_symbol, stage = 'aggTrade')
                    return (sData_symbol, 'aggTrade', False)
                
                #[1-2-2-2]: The Aggregate TID Of This Stream Is After The Expeceted. Fetch.
                elif sData_aggTID_prev+1 < sData_aggTID:
                    fetchRequest = ('aggTID', 
                                    (sData_aggTID_prev+1, 
                                     sData_aggTID-1))

            # Only The First Accepted Trade Per Minute (Or A Trade After A
            # Paper Close) Adds Evidence. Reuse The Existing Parsed Timestamp.
            paperState = sd_symbol.get('paperNoTrade')
            if paperState is not None:
                previousTS = paperState['lastTradeTS']
                if previousTS is None or not previousTS <= sData_tradeTime_int < previousTS+60:
                    opened = sData_tradeTime_int//60*60
                    paperState['lastTradeTS'] = opened
                    if paperState['startTS'] <= opened or opened in paperState['minutes']:
                        paperState['required'].add(opened)
                    if opened in paperState['minutes']:
                        paperState['minutes'][opened]['blocked'] = True
                    for sub in sd_symbol['subscriptions']:
                        sub.get('paperNoTradeResolved', set()).discard(opened)

            #[1-3]: If Need Fetch, Request It
            if fetchRequest is not None:
                reqParams = {'requestID':            None,
                             'fetchTargetRangeType': fetchRequest[0],
                             'fetchTargetRanges':    [fetchRequest[1],]}
                self.__addFetchRequest(symbol        = sData_symbol, 
                                       target        = 'aggTrade', 
                                       cause         = 'stream', 
                                       requestParams = reqParams)
                sd_aggTrades['waitingFetch'] = True

            #[1-4]: Base Data Formatting
            at_base = (sData_aggTID,
                       sData_tradePrice,
                       sData_quantity,
                       sData_maker,
                       sData_lastTID-sData_firstTID+1,
                       sData_tradeTime
                      )

            #[1-5]: Data Formatting & Data Update
            #---[1-5-1]: If Waiting Fetch, Add Base Data To Buffer
            if sd_aggTrades['waitingFetch']:
                sd_aggTrades['buffer'].append(at_base)

            #---[1-5-2]: Continuous Case, Update Intervalized AggTrades
            else:
                #[1-5-2-1]: Collect Base Data
                aggTrades_base = list(sd_aggTrades['buffer'])+[at_base,] if sd_aggTrades['buffer'] else (at_base,)

                #[1-5-2-2]: Process Base Data
                sd_aggTrades_aggTrades = sd_aggTrades['aggTrades']
                lastInterval           = sd_aggTrades['lastInterval']
                for at_base in aggTrades_base:
                    #[1-5-2-2-1]: Unpack Base Data
                    (db_aggTID, 
                     db_tradePrice, 
                     db_quantity, 
                     db_maker,
                     db_nTrades,
                     db_tradeTime) = at_base
                    db_intervalTS = func_gnitt(intervalID = KLINTERVAL, timestamp = db_tradeTime, mrktReg = None, nTicks = 0)
                    
                    #[1-5-2-2-2]: Interval Conditions Check
                    #---[1-5-2-2-3-1]: Interval Reversal Check (This Should Not Happen, But Placed Here For Possible Debugging In Case Of A System Logic Flow Failure)
                    if (lastInterval is not None) and (db_intervalTS < lastInterval[ATINDEX_OPENTIME]):
                        self.__logger(message = (f"A Future Interval Timestamp Detected During AggTrade Stream Intervalization. This Means A System Logic Failure. Developer Attention Advised.\n"
                                                 f" * Stream Data:                 {streamData}\n"
                                                 f" * Current  Interval Timestamp: {db_intervalTS}\n"
                                                 f" * Previous Interval Timestamp: {lastInterval[ATINDEX_OPENTIME]}"
                                                ),
                                      logType = 'Warning', 
                                      color   = 'light_red')
                        return (sData_symbol, 'aggTrade', False)
                    #---[1-5-2-2-3-2]: Expected Cases
                    ic_newInterval = (lastInterval is None) or (lastInterval[ATINDEX_OPENTIME] < db_intervalTS)
                    
                    #[1-5-2-2-4]: On New Interval
                    if ic_newInterval:
                        #[1-5-2-2-4-1]: Expired Previous Interval Closing & Gap Filling
                        if lastInterval is not None:
                            li_openTS = lastInterval[ATINDEX_OPENTIME]

                            #[1-5-2-2-4-1-1]: Record The Last Interval As Closed And Save To The Announcement Buffer (If It Is Not Yet Closed)
                            if not lastInterval[ATINDEX_CLOSED]:
                                lastInterval[ATINDEX_CLOSED] = True
                                sd_aggTrades_aggTrades[li_openTS] = tuple(lastInterval)

                            #[1-5-2-2-4-1-2]: Fill In Any Gaps With Dummy AggTrades Interval Data
                            di_openTS = func_gnitt(intervalID = KLINTERVAL, timestamp = li_openTS, mrktReg = None, nTicks = 1)
                            while di_openTS < db_intervalTS:
                                di_openTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = di_openTS, mrktReg = None, nTicks = 1)
                                dummyInterval = (di_openTS,              #[0]: openTS
                                                 di_openTS_next-1,       #[1]: closeTS
                                                 None,                   #[2]: quantity_buy
                                                 None,                   #[3]: quantity_sell
                                                 None,                   #[4]: nTrades_buy
                                                 None,                   #[5]: nTrades_sell
                                                 None,                   #[6]: notional_buy
                                                 None,                   #[7]: notional_sell
                                                 True,                   #[8]: closed
                                                 FORMATTEDDATATYPE_DUMMY #[9]: aggTradeType
                                                )
                                sd_aggTrades_aggTrades[di_openTS] = dummyInterval
                                di_openTS = di_openTS_next

                        #[1-5-2-2-4-2]: New Interval Setup
                        db_intervalTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = db_intervalTS, mrktReg = None, nTicks = 1)
                        lastInterval = [db_intervalTS,             #[0]: openTS
                                        db_intervalTS_next-1,      #[1]: closeTS
                                        0,                         #[2]: quantity_buy
                                        0,                         #[3]: quantity_sell
                                        0,                         #[4]: nTrades_buy
                                        0,                         #[5]: nTrades_sell
                                        0,                         #[6]: notional_buy
                                        0,                         #[7]: notional_sell
                                        False,                     #[8]: closed
                                        FORMATTEDDATATYPE_STREAMED #[9]: aggTradeType
                                        ]
                        sd_aggTrades['lastInterval'] = lastInterval
                            
                    #[1-5-2-2-5]: Interval Update
                    if db_maker:
                        lastInterval[ATINDEX_QUANTITYSELL] = round(lastInterval[ATINDEX_QUANTITYSELL]+db_quantity, sd_quantityPrecision)
                        lastInterval[ATINDEX_NTRADESSELL]  += db_nTrades
                        lastInterval[ATINDEX_NOTIONALSELL] = round(lastInterval[ATINDEX_NOTIONALSELL]+db_quantity*db_tradePrice, sd_quotePrecision)
                    else:
                        lastInterval[ATINDEX_QUANTITYBUY] = round(lastInterval[ATINDEX_QUANTITYBUY]+db_quantity, sd_quantityPrecision)
                        lastInterval[ATINDEX_NTRADESBUY]  += db_nTrades
                        lastInterval[ATINDEX_NOTIONALBUY] = round(lastInterval[ATINDEX_NOTIONALBUY]+db_quantity*db_tradePrice, sd_quotePrecision)

                    #[1-5-2-2-6]: Interval Tuplization & Announcement Buffer Update
                    if 'paperClosedTimestamp' in sd_aggTrades and sd_aggTrades['paperClosedTimestamp'] == db_intervalTS:
                        previous = sd_aggTrades.get('paperCloseSnapshot')
                        if previous is not None and tuple(lastInterval[2:8]) != previous[2:8]:
                            self.__logger(message = (f"Late AggTrade After Reconciled Paper Minute Close. Storage Retains The Corrected Original. "
                                                     f"symbol={sData_symbol} timestamp={db_intervalTS} aggTID={db_aggTID} "
                                                     f"previous_counts={previous[4:6]} current_counts={tuple(lastInterval[4:6])}"),
                                          logType = 'Warning', color = 'light_magenta')
                            _diagnostic('market_provisional_correction', symbol = sData_symbol, stage = 'aggTrade')
                            sd_aggTrades['paperCloseSnapshot'] = tuple(lastInterval)
                    sd_aggTrades_aggTrades[db_intervalTS] = tuple(lastInterval)
                    
                #[1-5-2-3]: Clear Buffer
                sd_aggTrades['buffer'].clear()

            #[1-6]: Save The Last Stream
            sd_aggTrades['lastStream'] = sData_aggTID

            #[1-7]: Identifier Return
            if sd_aggTrades['waitingFetch']: return (sData_symbol, 'aggTrade', False)
            else:                            return (sData_symbol, 'aggTrade', True)
        
        #[2]: Exception Handling
        except Exception as e:
            if 'sd_symbol' in locals() and sd_symbol is not None and 'paperNoTrade' in sd_symbol:
                sd_symbol['paperNoTrade']['warmup'] = True
            self.__logger(message = (f"Unexpected Error Occurred While Attempting To Process AggTrade Stream Data\n"
                                     f" * Stream Data:    {streamData}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')
            return (None, 'aggTrade', False)

    """
    streamData = {'e': 'metric',        # Event type
                  'E': 1789079700,      # Open Time
                  'a': 1789079999,      # Close Time
                  's': symbol,          # Symbol
                  'o': 106716.993,      # Open Interest
                  'v': 8468228171.9346, # Open Interest Value
                  'r': 1.16352201       # Long Short Ratio
                  'x': True}            # Is This Metric Closed?
    """ #Expand to check an aggTrade stream data example
    def __processInternalStreamMessages_Metric(self, streamData, ignoreFetchWaitCheck = False, updatePollingRetry = False):
        #[1]: Process Attempt
        try:
            #[1-1]: Data Read
            sData_symbol   = streamData['s']
            sData_openTS   = streamData['E']
            sData_closeTS  = streamData['a']
            sData_oi       = self.__metricValue(streamData.get('o'))
            sData_oiValue  = self.__metricValue(streamData.get('v'))
            sData_lsRatio  = self.__metricValue(streamData.get('r'))
            sData_closed   = streamData['x']

            #[1-2]: Instances & Continuity Check
            sd_symbol = self.__binance_TWM_StreamingData.get(sData_symbol, None)
            if sd_symbol is None: return (None, None, False)
            sd_metrics = sd_symbol['metrics']
            sd_ls      = sd_metrics['lastStream']
            active = sd_metrics['lastInterval']
            if not ignoreFetchWaitCheck and active is not None and sData_openTS < active[METRICINDEX_OPENTIME]:
                self.__logger(message = (f"A Past Interval Timestamp Detected During Internal Metric Stream Handling. This Means A System Logic Failure. Developer Attention Advised.\n"
                                         f" * Stream Data:                 {streamData}\n"
                                         f" * Current  Interval Timestamp: {sData_openTS}\n"
                                         f" * Previous Interval Timestamp: {active[METRICINDEX_OPENTIME]}"
                                        ),
                              logType = 'Warning',
                              color   = 'light_red')
                return (sData_symbol, 'metric', False)
            ftr        = None
            func_gnitt = auxiliaries.getNextIntervalTickTimestamp
            if sd_ls is not None:
                m_openTS_prev, m_closed_prev = sd_ls
                
                #[1-2-1]: OpenTS_new < OpenTS_prev -> Ignore
                if sData_openTS < m_openTS_prev and not ignoreFetchWaitCheck:
                    return (sData_symbol, 'metric', False)
                
                #[1-2-2]: OpenTS_prev == OpenTS_new -> Check Closed
                elif m_openTS_prev == sData_openTS:
                    #[1-2-2-2]: Same Timestamp, But Already Closed -> Ignore
                    existing = sd_metrics['lastInterval']
                    if m_closed_prev and (existing is None or existing[METRICINDEX_OPENTIME] != sData_openTS
                                          or (existing[2] is not None and existing[3] is not None and existing[4] is not None)):
                        return (sData_symbol, 'metric', False)

                #[1-2-3]: OpenTS_prev < OpenTS_new -> Check Closed & Next Expected Interval
                elif m_openTS_prev < sData_openTS:
                    #[1-2-3-1]: Future Timestamp, And Previous Closed. Check Next Expected
                    if m_closed_prev:
                        kl_openTS_expected = func_gnitt(intervalID = KLINTERVAL, 
                                                        timestamp  = m_openTS_prev,
                                                        mrktReg    = None, 
                                                        nTicks     = 1)
                        #[1-2-3-1-1]: Next Timestamp Is Not The Expected -> Request Fetch
                        if kl_openTS_expected != sData_openTS:
                            ftr = (kl_openTS_expected, sData_openTS-1)
                    #[1-2-3-2]: Future Timestamp, And Previous Still Open -> Request Fetch
                    else:
                        ftr = (m_openTS_prev, sData_openTS-1)

            #[1-3]: If Need Fetch, Request It
            if ftr is not None:
                reqParams = {'requestID':            None,
                             'fetchTargetRangeType': 'timestamp',
                             'fetchTargetRanges':    [ftr,]}
                self.__addFetchRequest(symbol        = sData_symbol, 
                                       target        = 'metric', 
                                       cause         = 'stream', 
                                       requestParams = reqParams)
                sd_metrics['waitingFetch'] = True

            #[1-4]: Base Data Formatting
            m_base = (sData_openTS,
                      sData_closeTS,
                      sData_oi,
                      sData_oiValue,
                      sData_lsRatio,
                      sData_closed,
                      FORMATTEDDATATYPE_STREAMED if sData_oi is not None and sData_oiValue is not None and sData_lsRatio is not None
                      else FORMATTEDDATATYPE_INCOMPLETE)

            #[1-5]: Data Formatting & Data Update
            #---[1-5-1]: If Waiting Fetch, Add Base Data To Buffer
            if not ignoreFetchWaitCheck and sd_metrics['waitingFetch']:
                sd_metrics['buffer'].append(m_base)

            #---[1-5-2]: Continuous Case, Update Metrics
            else:
                #[1-5-2-1]: Collect Base Data
                ms_base = list(sd_metrics['buffer'])+[m_base,] if sd_metrics['buffer'] else (m_base,)

                #[1-5-2-2]: Process Base Data
                sd_metrics_metrics = sd_metrics['metrics']
                lastInterval       = sd_metrics['lastInterval']
                for m_base in ms_base:
                    #[1-5-2-2-1]: Unpack Base Data
                    (m_openTS,
                     m_closeTS,
                     m_oi,
                     m_oiValue,
                     m_lsRatio,
                     m_closed,
                     m_source) = m_base
                    db_intervalTS = m_openTS

                    #[1-5-2-2-2]: Interval Conditions Check
                    #---[1-5-2-2-2-1]: Late Backfills May Precede The Active Interval
                    isLate = lastInterval is not None and db_intervalTS < lastInterval[METRICINDEX_OPENTIME]
                    ic_newInterval = (lastInterval is None) or (lastInterval[METRICINDEX_OPENTIME] < db_intervalTS)

                    #[1-5-2-2-3]: On New Interval
                    if ic_newInterval:
                        #[1-5-2-2-3-1]: Gap Filling (Dummy Metrics For Any Skipped Intervals)
                        if lastInterval is not None:
                            li_openTS = lastInterval[METRICINDEX_OPENTIME]
                            di_openTS = func_gnitt(intervalID = KLINTERVAL, timestamp = li_openTS, mrktReg = None, nTicks = 1)
                            while di_openTS < db_intervalTS:
                                di_openTS_next = func_gnitt(intervalID = KLINTERVAL, timestamp = di_openTS, mrktReg = None, nTicks = 1)
                                dummyInterval = (di_openTS,               #[0]: openTS
                                                 di_openTS_next-1,        #[1]: closeTS
                                                 None,                    #[2]: open_interest
                                                 None,                    #[3]: open_interest_value
                                                 None,                    #[4]: long_short_ratio
                                                 True,                    #[5]: closed
                                                 FORMATTEDDATATYPE_DUMMY) #[6]: mType
                                sd_metrics_metrics[di_openTS] = dummyInterval
                                di_openTS = di_openTS_next

                    #[1-5-2-2-4]: This Interval Save
                    if lastInterval is not None and lastInterval[METRICINDEX_OPENTIME] == m_openTS:
                        existing = lastInterval
                    elif isLate:
                        pending = sd_metrics.get('pendingIntervals')
                        existing = pending.pop(m_openTS, None) if pending else None
                        if pending is not None and not pending:
                            sd_metrics.pop('pendingIntervals', None)
                        if existing is None:
                            existing = sd_metrics_metrics.get(m_openTS)
                    else:
                        existing = None
                    if existing is not None:
                        if existing[2] is not None: m_oi      = existing[2]
                        if existing[3] is not None: m_oiValue = existing[3]
                        if existing[4] is not None: m_lsRatio = existing[4]
                        m_closed = existing[METRICINDEX_CLOSED] or m_closed
                    m_source = ((m_source if m_source in (FORMATTEDDATATYPE_FETCHED, FORMATTEDDATATYPE_STREAMED) else FORMATTEDDATATYPE_STREAMED)
                                if m_oi is not None and m_oiValue is not None and m_lsRatio is not None
                                else FORMATTEDDATATYPE_INCOMPLETE)
                    interval     = [m_openTS,     #[0]: openTS
                                    m_closeTS,    #[1]: closeTS
                                    m_oi,         #[2]: open_interest
                                    m_oiValue,    #[3]: open_interest_value
                                    m_lsRatio,    #[4]: long_short_ratio
                                    m_closed,     #[5]: closed
                                    m_source]     #[6]: mType
                    if lastInterval is None or lastInterval[METRICINDEX_OPENTIME] <= m_openTS:
                        lastInterval = interval
                        sd_metrics['lastInterval'] = lastInterval

                    #[1-5-2-2-5]: Interval Tuplization & Announcement Buffer Update
                    sd_metrics_metrics[m_openTS] = tuple(interval)
                    if sd_metrics['waitingFetch'] and m_closed and m_source == FORMATTEDDATATYPE_INCOMPLETE:
                        pending = sd_metrics.setdefault('pendingIntervals', {})
                        bucket = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = m_openTS, mrktReg = None, nTicks = 0)
                        for timestamp in tuple(pending):
                            if timestamp < bucket:
                                del pending[timestamp]
                        pending[m_openTS] = tuple(interval)

                #[1-5-2-3]: Clear Buffer
                sd_metrics['buffer'].clear()

                if updatePollingRetry:
                    bucket = func_gnitt(intervalID = KLINTERVAL_METRICS, timestamp = sData_openTS, mrktReg = None, nTicks = 0)
                    if lastInterval[2] is not None and lastInterval[3] is not None and lastInterval[4] is not None:
                        sd_metrics['pollingRetry'] = None
                    else:
                        retry = sd_metrics.get('pollingRetry')
                        attempts = retry[1]+1 if retry is not None and retry[0] == bucket else 1
                        sd_metrics['pollingRetry'] = (bucket, attempts, time.time()+min(5*2**min(attempts-1, 3), 40))

            #[1-6]: Save The Last Stream
            if sd_ls is None or sd_ls[0] <= sData_openTS:
                sd_metrics['lastStream'] = (sData_openTS, sData_closed or (sd_ls is not None and sd_ls[0] == sData_openTS and sd_ls[1]))

            #[1-7]: Identifier Return
            if not ignoreFetchWaitCheck and sd_metrics['waitingFetch']: return (sData_symbol, 'metric', False)
            else:                                                       return (sData_symbol, 'metric', True)

        #[2]: Exception Handling
        except Exception as e:
            self.__logger(message = (f"Unexpected Error Occurred While Attempting To Process Internal Metric Stream Data\n"
                                     f" * Stream Data:    {streamData}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          logType = 'Error', 
                          color   = 'light_red')
            return (None, None, False)
    #Server Response Handlers END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #FAR Handlers -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #<GUI>
    def __far_updateConfiguration(self, requester, requestID, newConfiguration):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)): return

        #[2]: Configuration Update
        #---[2-1]: Rate Limit IP Sharing Number
        if (type(newConfiguration['rateLimitIPSharingNumber']) == int) and (1 <= newConfiguration['rateLimitIPSharingNumber']) and (newConfiguration['rateLimitIPSharingNumber'] <= 5): 
            self.config_BinanceAPI['rateLimitIPSharingNumber'] = newConfiguration['rateLimitIPSharingNumber']
        #---[2-2]: Print Update
        self.config_BinanceAPI['print_Update'] = newConfiguration['print_Update']
        #---[2-3]: Print Warning
        self.config_BinanceAPI['print_Warning'] = newConfiguration['print_Warning']
        #---[2-4]: Print Error
        self.config_BinanceAPI['print_Error'] = newConfiguration['print_Error']

        #[3]: Save Configuration & Update Announcement
        self.__saveBinanceAPIConfig()
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CONFIGURATION', prdContent = self.config_BinanceAPI)

        #[4]: Return Result
        return {'result': True, 'message': "Configuration Successfully Updated!", 'configuration': self.config_BinanceAPI}
    




    #<DATAMANAGER>
    def __far_onSymbolCollectionUpdate(self, requester, updates):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            return

        #[2]: Instances
        meis     = self.__binance_MarketExchangeInfo_Symbols
        sTargets = self.__binance_TWM_StreamingTargets
        sQueue   = self.__binance_TWM_StreamQueue
        sData    = self.__binance_TWM_StreamingData
        fotsr   = self.__binance_firstOpenTSSearchRequests
        fotsq   = self.__binance_firstOpenTSSearchQueue
        frs     = self.__binance_fetchRequests
        frs_sbp = self.__binance_fetchRequests_SymbolsByPriority
        frs_bsp = self.__binance_fetchRequests_ByStreamPoll

        func_sendFARR = self.ipcA.sendFARR

        #[3]: Updates
        connectionIDsToExpire = set()
        #---[3-1]: Stream Targets and Queue
        for symbol, collStrm, collHist in updates:
            #[3-1-1]: Add The Symbol
            if collStrm:
                if symbol not in sTargets:
                    sTargets.add(symbol)
                    if meis[symbol]['status'] == 'TRADING':
                        sQueue.add(symbol)
            #[3-1-2]: Remove The Symbol
            else:
                if symbol in sTargets:
                    sTargets.remove(symbol)
                    sQueue.discard(symbol)
                    if symbol in sData:
                        connID_MAIN = sData[symbol]['connectionID_MAIN']
                        if connID_MAIN is not None: connectionIDsToExpire.add(connID_MAIN)
        #---[3-2]: Connections Expiration
        for connID in connectionIDsToExpire:
            self.__expireTWMStreamConnection(connectionID = connID)

        #[4]: Related Queues Termination & Clearing
        ct = self.__binance_fetchRequests_currentTarget
        for symbol, collStrm, collHist in updates:
            #[4-1]: Collecting Historical Check
            if collHist: continue

            interrupted = self.__interruptedDMFetchRequest
            if interrupted is not None and interrupted[0] == symbol:
                self.__clearInterruptedDMFetchRequest()

            #[4-2]: First Open Timestamp
            if symbol in fotsr:
                for target, request in fotsr[symbol].items():
                    if request is None: continue
                    func_sendFARR(targetProcess  = 'DATAMANAGER', 
                                  functionResult = {'symbol':      symbol,
                                                    'target':      target,
                                                    'firstOpenTS': None}, 
                                  requestID      = request['requestID'])
                del fotsr[symbol]
            fotsq.pop(symbol, None)

            #[4-3]: Market Data Fetch Requests
            if symbol in frs:
                frs_symbol = frs[symbol]
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    for cause in ('stream', 'poll', 'dm'):
                        rID = (target, cause)
                        if rID not in frs_symbol:         continue
                        if ct == (symbol, target, cause): self.__pauseFetchRequestCurrentTarget()
                        for request in frs_symbol[rID]:
                            if request['cause'] != 'dm': continue
                            if request.get('recentRecovery', False):
                                self.__recentRecoveryPending = max(0, getattr(self, '_BinanceAPIManager__recentRecoveryPending', 0)-1)
                            func_sendFARR(targetProcess  = 'DATAMANAGER',
                                          functionResult = {'target':       target,
                                                            'fetchedRange': None, 
                                                            'status':       'terminate', 
                                                            'data':         None}, 
                                          requestID      = request['requestID'], 
                                          complete       = True)
                del frs[symbol]
            
            #[4-4]: Market Data Fetch Priortization
            for symbols in frs_sbp.values():
                symbols.discard(symbol)
            frs_bsp.discard(symbol)

        #[5]: Streaming Data Clearing
        for symbol, collStrm, collHist in updates:
            if not collStrm: sData.pop(symbol, None)

    def __far_addFirstOpenTSSearchRequest(self, requester, requestID, symbol, target):
        #[1]: Symbol Existence Check
        if symbol not in self.__binance_MarketExchangeInfo_Symbols:
            return
        
        #[2]: Target Check
        if target not in ('kline', 'depth', 'aggTrade', 'metric'):
            return
        
        #[3]: Symbol Request Queue
        foTSsr = self.__binance_firstOpenTSSearchRequests
        if symbol not in foTSsr:
            foTSsr[symbol] = {'kline':    None,
                              'depth':    None,
                              'aggTrade': None,
                              'metric':   None}
        
        #[4]: Request Update
        request = {'symbol':      symbol,
                   'requester':   requester,
                   'requestID':   requestID,
                   '_status':     'pending',
                   '_GBVFFuture': None,
                   '_DBVFFuture': None,
                   '_waitUntil':  0}
        foTSsr[symbol][target] = request

        #[5]: Market Fetch Request Handling Pause
        self.__pauseFetchRequestCurrentTarget()
    
    def __far_addFetchRequestQueue(self, requester, requestID, symbol, target, fetchTargetRanges, recentRecovery = False):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            return

        #[2]: Symbol Check
        if symbol not in self.__binance_TWM_StreamingData:
            self.ipcA.sendFARR(targetProcess  = requester, 
                               functionResult = {'target':       target,
                                                 'status':       'terminate', 
                                                 'data':         None, 
                                                 'fetchedRange': None}, 
                               requestID      = requestID, 
                               complete       = True)
            return

        #[3]: Request Generation
        requestParams = {'requestID':            requestID,
                         'fetchTargetRangeType': 'timestamp',
                         'fetchTargetRanges':    fetchTargetRanges,
                         'recentRecovery':       recentRecovery}
        self.__addFetchRequest(symbol = symbol, target = target, cause = 'dm', requestParams = requestParams)

    def __initializeFetchDispatchState(self):
        self.__fetchDispatches = dict()
        self.__fetchDispatchRows = 0
        self.__fetchDispatchID = time.time_ns()
        self.__fetchDispatchLastProbe = 0

    def __probeFetchDispatches(self):
        now = time.monotonic()
        if not self.__fetchDispatches or now-self.__fetchDispatchLastProbe < 1:
            return
        expired = [dispatchID for dispatchID, (_, sent) in self.__fetchDispatches.items() if now-sent >= 1]
        if expired:
            self.ipcA.sendFAR(targetProcess = 'DATAMANAGER', functionID = 'probeMarketDataFetchDispatches',
                              functionParams = {'dispatchIDs': expired}, farrHandler = None)
            self.__fetchDispatchLastProbe = now

    def __dispatchHistoryData(self, fetchTask, target, requestID, isComplete, chunked):
        if self.__binance_fetchRequests_dmCausePause or fetchTask.get('_dispatchBlocked', False):
            return False
        self.__probeFetchDispatches()
        chunks = fetchTask['data'] if chunked else (fetchTask['data'],)
        chunkIndex = fetchTask.get('_dispatchChunk', 0)
        rowIndex = fetchTask.get('_dispatchRow', 0)
        while chunkIndex < len(chunks) and rowIndex >= len(chunks[chunkIndex]):
            chunkIndex += 1
            rowIndex = 0
        if chunkIndex >= len(chunks):
            if isComplete:
                self.ipcA.sendFARR(targetProcess = 'DATAMANAGER',
                                   functionResult = {'target': target, 'fetchedRange': None, 'status': 'complete', 'data': []},
                                   requestID = requestID, complete = True)
            return True
        nRows = min(1440, len(chunks[chunkIndex])-rowIndex)
        if 14400 < self.__fetchDispatchRows+nRows:
            return False
        rows = chunks[chunkIndex][rowIndex:rowIndex+nRows]
        rowEnd = rowIndex+len(rows)
        finalChunk = rowEnd == len(chunks[chunkIndex]) and not any(chunks[chunkIndex+1:])
        complete = isComplete and finalChunk
        self.__fetchDispatchID += 1
        dispatchID = self.__fetchDispatchID
        self.__fetchDispatches[dispatchID] = (len(rows), time.monotonic())
        self.__fetchDispatchRows += len(rows)
        try:
            self.ipcA.sendFARR(targetProcess = 'DATAMANAGER',
                               functionResult = {'target': target, 'fetchedRange': [rows[0][0], rows[-1][1]],
                                                 'status': 'complete' if complete else 'fetching',
                                                 'data': rows, 'dispatchID': dispatchID},
                               requestID = requestID, complete = complete)
        except Exception:
            self.__fetchDispatches.pop(dispatchID)
            self.__fetchDispatchRows -= len(rows)
            raise
        if finalChunk:
            fetchTask.pop('_dispatchChunk', None)
            fetchTask.pop('_dispatchRow', None)
            return True
        if chunked and rowEnd == len(chunks[chunkIndex]):
            chunks[chunkIndex] = []
            chunkIndex += 1
            rowEnd = 0
        fetchTask['_dispatchChunk'] = chunkIndex
        fetchTask['_dispatchRow'] = rowEnd
        return False

    def __far_acknowledgeMarketDataFetch(self, requester, dispatchIDs):
        if requester != 'DATAMANAGER':
            return
        for dispatchID in dispatchIDs:
            pending = self.__fetchDispatches.pop(dispatchID, None)
            if pending is not None:
                self.__fetchDispatchRows -= pending[0]

    def __far_pauseMarketDataFetch(self, requester):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            return
        
        #[2]: Market Data Fetch Pause Flag Update
        self.__binance_fetchRequests_dmCausePause = True
        self.__clearInterruptedDMFetchRequest()

    def __far_continueMarketDataFetch(self, requester):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            return
        
        #[2]: Market Data Fetch Pause Flag Update
        self.__binance_fetchRequests_dmCausePause = False





    #<TRADEMANAGER>
    def __closeAccountClient(self, client):
        if client is not None:
            try:
                client.close_connection()
            except Exception:
                pass

    def __activationError(self, error, stage):
        # Only typed codes and fixed labels leave authentication. Never format
        # exception messages, response bodies, request URLs, headers or keys.
        code = getattr(error, 'code', None)
        status = getattr(error, 'status_code', None)
        if isinstance(error, _RESTCooldownError) or status in (418, 429) or code == -1003:
            reason = 'RATE_LIMITED'
        elif code == -1021:
            reason = 'TIMESTAMP_REJECTED'
        elif code == -1022:
            reason = 'SIGNATURE_REJECTED'
        elif code == -2014:
            reason = 'API_KEY_REJECTED'
        elif code == -2015:
            reason = 'API_ACCESS_DENIED'
        elif isinstance(error, (requests.exceptions.Timeout, TimeoutError)):
            reason = 'NETWORK_TIMEOUT'
        elif isinstance(error, (requests.exceptions.ConnectionError, ConnectionError, OSError)):
            reason = 'NETWORK_UNAVAILABLE'
        elif isinstance(error, (KeyError, TypeError, ValueError)):
            reason = 'INVALID_RESPONSE'
        else:
            reason = 'UNEXPECTED_ERROR'
        return {'result': False, 'failType': 'ACTIVATIONERROR',
                'errorStage': stage, 'errorCode': reason}

    def __far_generateAccountInstance(self, requester, requestID, localID, uid, apiKey, secretKey):
        #[1]: Source Check
        if requester != 'TRADEMANAGER':
            return {'result': False, 'failType': 'INVALIDREQUESTER'}

        #[2]: Server Check
        if not self.__connection_serverAvailable:
            return {'result': False, 'failType': 'SERVERUNAVAILABLE'}

        #[3]: Pending Order And Activation Number Checks
        if any(orderKey[0] == localID for orderKey in self.__binance_createdOrders):
            return {'result': False, 'failType': 'ORDERSTATUSPENDING'}
        if not (len(self.__binance_activatedAccounts_LocalIDs) < self.__binance_activatedAccounts_maxActivation):
            return {'result': False, 'failType': 'MAXACTIVATIONREACHED'}

        #[4]: Client Generation And Existing Authentication (No Time Adjustment)
        newAccount = None
        stage = 'CLIENT_SETUP'
        try:
            newAccount = self.__callREST(binance.Client, _stage = 'client_setup', api_key=apiKey, api_secret=secretKey)
            stage = 'GET_ACCOUNT'
            newAccount_uid = self.__callREST(newAccount.get_account, _stage = 'get_account')['uid']
            stage = 'GET_API_PERMISSIONS'
            newAccount_enableFutures = self.__callREST(newAccount.get_account_api_permissions, _stage = 'get_api_permissions')['enableFutures']
        except Exception as error:
            self.__closeAccountClient(newAccount)
            return self.__activationError(error, stage)

        #[5]: UID Check
        if newAccount_uid != uid:
            self.__closeAccountClient(newAccount)
            return {'result': False, 'failType': 'UIDMISMATCH'}

        #[6]: Future Enabled Check
        if not newAccount_enableFutures:
            self.__closeAccountClient(newAccount)
            return {'result': False, 'failType': 'FUTURESDISABLED'}

        #[7]: Existing Authority Remains REST -> TRADEMANAGER
        oldAccount = self.__binance_client_users.get(localID)
        if oldAccount is not None or localID in self.__accountShadowStreams:
            self.enableAccountShadow(localID, enabled=False)
        self.__binance_client_users[localID] = {'accountInstance': newAccount,
                                                'nConsecutiveDataReadFails': 0}
        self.__binance_activatedAccounts_LocalIDs.add(localID)
        self.__binance_activatedAccounts_dataReadRequest = True
        self.__computeActivatedAccountsDataReadInterval()
        # Observational startup cannot change successful authentication.
        self.enableAccountShadow(localID, enabled=True)
        if oldAccount is not None:
            self.__closeAccountClient(oldAccount['accountInstance'])
        return {'result': True, 'failType': None}

    def __far_removeAccountInstance(self, requester, requestID = None, localID = None):
        #[1]: Source Check
        if requester != 'TRADEMANAGER': 
            return {'result': False, 'failType': 'INVALIDREQUESTER'}

        #[2]: ID And Pending Order Checks
        if localID not in self.__binance_client_users:
            self.enableAccountShadow(localID, enabled=False)
            return {'result': True, 'failType': None}
        if any(orderKey[0] == localID for orderKey in self.__binance_createdOrders):
            return {'result': False, 'failType': 'ORDERSTATUSPENDING'}

        #[3]: Removal
        #---[3-1]: Account Shadow Removal
        self.enableAccountShadow(localID, enabled=False)
        #---[3-2]: Account Removal
        removedAccount = self.__binance_client_users.pop(localID)
        self.__closeAccountClient(removedAccount['accountInstance'])
        self.__binance_activatedAccounts_LocalIDs.discard(localID)
        #---[3-3]: Account Data Read Interval Update
        self.__computeActivatedAccountsDataReadInterval()
        return {'result': True, 'failType': None}
    
    def __far_cancelATMOpenOrders(self, requester, requestID, localID):
        #[1]: Request And Account Checks
        if requester != 'TRADEMANAGER':
            return {'result': False, 'failType': 'INVALIDREQUESTER'}
        if not self.__connection_serverAvailable:
            return {'result': False, 'failType': 'SERVERUNAVAILABLE'}
        if localID not in self.__binance_client_users:
            return {'result': False, 'failType': 'LOCALIDNOTFOUND'}
        if localID not in self.__binance_activatedAccounts_LocalIDs:
            return {'result': False, 'failType': 'ACCOUNTNOTACTIVATED'}

        #[2]: Cancellation (Order Creation And This FAR Run Serially On The Main Thread)
        cancelResult, failType = self.__cancelATMOpenOrders(client = self.__binance_client_users[localID]['accountInstance'], localID = localID)
        for orderKey, createdOrder in self.__binance_createdOrders.items():
            if orderKey[0] == localID:
                createdOrder['cancellationPending'] = True
                createdOrder['lastCheckTime'] = 0
        if not cancelResult:
            return {'result': False, 'failType': failType}

        #[3]: Preserve Tracking Until The Existing Final-State And Fill Checks Complete
        if not self.__checkCreatedOrdersCompletion(localID = localID):
            return {'result': False, 'failType': 'ORDERSTATEUNKNOWN'}
        if any(orderKey[0] == localID for orderKey in self.__binance_createdOrders):
            return {'result': False, 'failType': 'ORDERSTATUSPENDING'}
        return {'result': True, 'failType': None}

    def __far_setPositionMarginType(self, requester, requestID, localID, positionSymbol, newMarginType):
        #[1]: Source Check
        if requester != 'TRADEMANAGER':
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'INVALIDREQUESTER'}

        #[2]: Server Availability Check
        if not self.__connection_serverAvailable:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'SERVERUNAVAILABLE'}

        #[3]: Account Check
        if localID not in self.__binance_client_users:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'LOCALIDNOTFOUND'}

        #[4]: Account Activation Check
        if localID not in self.__binance_activatedAccounts_LocalIDs:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'ACCOUNTNOTACTIVATED'}

        #[5]: Margin Type Check
        if newMarginType not in ('ISOLATED', 'CROSSED'):
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'MARGINTYPEERROR'}

        #[6]: Update Attempt
        try:
            apiResult = self.__callREST(self.__binance_client_users[localID]['accountInstance'].futures_change_margin_type, _stage = 'futures_change_margin_type', symbol = positionSymbol, marginType = newMarginType)
        except Exception as e: 
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': False, 'failType': 'APIERROR', 'errorMessage': str(e)}

        #[7]: Result Return
        return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'MARGINTYPEUPDATE', 'result': True,  'apiResult': apiResult}
    
    def __far_setPositionLeverage(self, requester, requestID, localID, positionSymbol, newLeverage):
        #[1]: Source Check
        if requester != 'TRADEMANAGER':
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': False, 'failType': 'INVALIDREQUESTER'}

        #[2]: Server Availability Check
        if not self.__connection_serverAvailable:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': False, 'failType': 'SERVERUNAVAILABLE'}

        #[3]: Account Check
        if localID not in self.__binance_client_users:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': False, 'failType': 'LOCALIDNOTFOUND'}

        #[4]: Account Activation Check
        if localID not in self.__binance_activatedAccounts_LocalIDs:
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': False, 'failType': 'ACCOUNTNOTACTIVATED'}
        
        #[5]: Update Attempt
        try:
            apiResult = self.__callREST(self.__binance_client_users[localID]['accountInstance'].futures_change_leverage, _stage = 'futures_change_leverage', symbol = positionSymbol, leverage = newLeverage)
        except Exception as e: 
            return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': False, 'failType': 'APIERROR', 'errorMessage': str(e)}

        #[6]: Result Return
        return {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'LEVERAGEUPDATE', 'result': True,  'apiResult': apiResult}
    
    def __far_createOrder(self, requester, requestID, localID, positionSymbol, orderParams, measurementStrategyID=None):
        #[1]: Source Check
        if requester != 'TRADEMANAGER':
            self.ipcA.sendFARR(targetProcess  = requester, 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'INVALIDREQUESTER', 'errorMessage': None},      
                               requestID      = requestID,
                               complete       = True)
            return

        #[2]: Server Availability Check
        if not self.__connection_serverAvailable:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'SERVERUNAVAILABLE', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return

        #[3]: Account Check
        if localID not in self.__binance_client_users:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER',
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'LOCALIDNOTFOUND', 'errorMessage': None},      
                               requestID      = requestID,
                               complete       = True)
            return

        #[4]: Account Activation Check
        if localID not in self.__binance_activatedAccounts_LocalIDs:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'ACCOUNTNOTACTIVATED', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return
            
        #[5]: Pending Client Order ID And API Rate Limit Checks
        # Creation, cancellation and status checks run serially on the main thread.
        coID     = orderParams['newClientOrderId']
        orderKey = (localID, coID)
        if orderKey in self.__binance_createdOrders:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER',
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'DUPLICATECLIENTORDERID', 'errorMessage': 'Client order ID is already tracked for this account; the existing order is unchanged.'},
                               requestID      = requestID,
                               complete       = True)
            return
        if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_ORDERS, weight = 1, apply = True):
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': 'APIRATELIMITREACHED', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return
            
        #[6]: Order Creation Attempt
        client = self.__binance_client_users[localID]['accountInstance']
        orderIdentity = (orderParams['side'], orderParams['type'], float(orderParams['quantity']))
        #---[6-1]: Order Params Completion
        orderParams['newOrderRespType'] = "RESULT"
        #---[6-2]: Order Creation Request
        response_createOrder = None
        errorMsg             = None
        isAmbiguous          = False
        postOnlyRejected     = False
        errorCode            = None
        # Optional observer metadata is never forwarded to the exchange. A
        # failed observer cannot alter order dispatch, response or timeouts.
        measurementObserver = None
        if measurementStrategyID == 'two_symbol_measurement' or _diagnosticsEnabled():
            try:
                measurementObserver = getattr(self, '_BinanceAPIManager__accountShadowStreams', {}).get(localID)
                if measurementObserver is not None:
                    measurementObserver.registerMeasurementOrder(coID,
                        strategyID=measurementStrategyID, symbol=positionSymbol,
                        sent_ms=time.time()*1000,
                        action='CLEAR' if orderParams.get('reduceOnly') is True else 'ENTRY')
            except Exception:
                measurementObserver = None
        if measurementObserver is None:
            _diagnostic('order_fill_accounting_unavailable', symbol=positionSymbol, reason='account_stream_disabled')
        try:                   
            response_createOrder = self.__callREST(client.futures_create_order, _stage = 'futures_create_order', **orderParams)
        except _RESTCooldownError as e:
            errorMsg = str(e)
            isAmbiguous = False
        except binance.exceptions.BinanceAPIException as e:
            errorMsg    = str(e)
            errorCode   = e.code if type(e.code) is int else None
            isAmbiguous = (e.code in (-1000, -1001, -1006, -1007, -1008))
            # Only the typed Binance API exception's numeric code is evidence.
            # Classification is shared by every account, symbol and strategy.
            postOnlyRejected = (errorCode == -5022 and
                orderParams.get('type') == 'LIMIT' and orderParams.get('timeInForce') == 'GTX')
        except Exception as e: #Network-Level Failure (Timeout, Connection Error, etc.) - The Request May Have Reached The Server
            errorMsg    = str(e)
            isAmbiguous = True
        if measurementObserver is not None:
            try:
                measurementObserver.recordMeasurementResponse(coID, time.time()*1000,
                    observed=response_createOrder is not None or errorCode is not None,
                    outcome=('acknowledged' if response_createOrder is not None else
                             'unknown' if isAmbiguous else 'rejected'))
            except Exception:
                pass

        #[7]: Response Parsing (The Order Is Already On The Server Here - A Parsing Failure Must Not Orphan It)
        orderResult = None
        isComplete  = None
        if response_createOrder is not None:
            try:
                orderResult = {'clientOrderId':    response_createOrder['clientOrderId'],
                               'status':           response_createOrder['status'],
                               'type':             response_createOrder['type'],
                               'side':             response_createOrder['side'],
                               'averagePrice':     self.__getValidOrderAveragePrice(response_createOrder.get('avgPrice')),
                               'originalQuantity': float(response_createOrder['origQty']),
                               'executedQuantity': float(response_createOrder['executedQty'])}
                isComplete = _BINANCE_ORDERSTATUS_INTERPRETATION[orderResult['status']]
                if (orderResult['clientOrderId'] != coID
                        or response_createOrder.get('symbol', positionSymbol) != positionSymbol
                        or (orderResult['side'], orderResult['type'], orderResult['originalQuantity']) != orderIdentity
                        or not math.isfinite(orderResult['originalQuantity'])
                        or not (0 <= orderResult['executedQuantity'] <= orderResult['originalQuantity'])
                        or (orderResult['status'] == 'FILLED' and orderResult['executedQuantity'] != orderResult['originalQuantity'])):
                    raise ValueError('Order creation response does not match the requested order.')
            except Exception as e:
                orderResult = None
                isAmbiguous = True
                errorMsg    = f"Order Response Parsing Failed: {e} / Raw: {response_createOrder}"

        #[8]: Average Price Completion
        if orderResult is not None and orderResult['averagePrice'] is None and 0 < orderResult['executedQuantity']:
            if self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = False, apply = True):
                try:
                    order_fromServer = self.__callREST(client.futures_get_order, _stage = 'futures_get_order', symbol            = positionSymbol,
                                                                origClientOrderId = coID)
                    if (order_fromServer['clientOrderId'] == coID
                            and order_fromServer.get('symbol', positionSymbol) == positionSymbol
                            and (order_fromServer['side'], order_fromServer['type'], float(order_fromServer['origQty'])) == orderIdentity
                            and float(order_fromServer['executedQty']) == orderResult['executedQuantity']):
                        orderResult['averagePrice'] = self.__getValidOrderAveragePrice(order_fromServer.get('avgPrice'))
                except Exception as e:
                    self.__logger(message = (f"Average Price Fetch Failed After Order Creation. The Order Will Be Tracked Via Status Check.\n"
                                             f" * Local ID:        {localID}\n"
                                             f" * Symbol:          {positionSymbol}\n"
                                             f" * Client Order ID: {coID}\n"
                                             f" * Error:           {e}"), 
                                  logType = 'Warning', 
                                  color   = 'light_magenta')

        #[9]: Response Dispatch
        #---[9-1]: Parsed, But Average Price Unavailable Despite Execution - Defer To Status Check
        if orderResult is not None and (orderResult['status'] == 'PENDING_CANCEL'
                                       or (orderResult['averagePrice'] is None and 0 < orderResult['executedQuantity'])):
            self.__binance_createdOrders[orderKey] = {'IPCRID':               requestID,
                                                  'localID':              localID, 
                                                  'positionSymbol':       positionSymbol, 
                                                  'orderIdentity':        orderIdentity,
                                                  'observedExecutedQuantity': orderResult['executedQuantity'],
                                                  'cancellationPending':  orderResult['status'] == 'PENDING_CANCEL',
                                                  'lastCheckTime':        0,
                                                  'lastExecutedQuantity': 0.0,   #Forces Dispatch On The First Successful Check
                                                  'nCheckFails':          0,
                                                  'unconfirmed':          False}

        #---[9-2]: Parsed Successfully
        elif orderResult is not None:
            #[9-2-1]: Base Response
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID':        localID, 
                                                 'positionSymbol': positionSymbol, 
                                                 'responseOn':     'CREATEORDER', 
                                                 'result':         True,
                                                 'orderResult':    orderResult,
                                                 'failType':       None,
                                                 'errorMessage':   None},
                               requestID = requestID, 
                               complete  = isComplete)

            #[9-2-2]: Order Tracker Update
            if not isComplete:
                self.__binance_createdOrders[orderKey] = {'IPCRID':               requestID,
                                                      'localID':              localID, 
                                                      'positionSymbol':       positionSymbol, 
                                                      'orderIdentity':        orderIdentity,
                                                      'lastCheckTime':        0,
                                                      'lastExecutedQuantity': orderResult['executedQuantity'],
                                                      'nCheckFails':          0,
                                                      'unconfirmed':          False}

        #---[9-3]: Ambiguous (Including Response Parsing Failure) - Register For Verification, Account Keeps Waiting (OCR Stays DISPATCHED)
        elif isAmbiguous:
            self.__binance_createdOrders[orderKey] = {'IPCRID':               requestID,
                                                  'localID':              localID, 
                                                  'positionSymbol':       positionSymbol, 
                                                  'orderIdentity':        orderIdentity,
                                                  'lastCheckTime':        0,
                                                  'lastExecutedQuantity': 0.0,
                                                  'nCheckFails':          0,
                                                  'unconfirmed':          True}
            self.__logger(message = (f"An Order Creation Request Returned An Ambiguous Result. The Order Will Be Verified Via Status Check.\n"
                                     f" * Local ID:        {localID}\n"
                                     f" * Symbol:          {positionSymbol}\n"
                                     f" * Client Order ID: {coID}\n"
                                     f" * Error:           {errorMsg}"), 
                          logType = 'Warning', 
                          color   = 'light_red')

        #---[9-4]: Certain API Error
        else: 
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CREATEORDER', 'result': False, 'orderResult': None, 'failType': ('ORDERREJECTED' if postOnlyRejected else 'APIERROR'), 'errorCode': errorCode, 'errorMessage': errorMsg},
                               requestID      = requestID, 
                               complete       = True)

    def __far_cancelOrder(self, requester, requestID, localID, positionSymbol, clientOrderID):
        #[1]: Source Check
        if requester != 'TRADEMANAGER':
            self.ipcA.sendFARR(targetProcess  = requester, 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'INVALIDREQUESTER', 'errorMessage': None},      
                               requestID      = requestID,
                               complete       = True)
            return

        #[2]: Server Availability Check
        if not self.__connection_serverAvailable:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'SERVERUNAVAILABLE', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return

        #[3]: Account Check
        if localID not in self.__binance_client_users:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER',
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'LOCALIDNOTFOUND', 'errorMessage': None},      
                               requestID      = requestID,
                               complete       = True)
            return

        #[4]: Account Activation Check
        if localID not in self.__binance_activatedAccounts_LocalIDs:
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'ACCOUNTNOTACTIVATED', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return
            
        #[5]: Tracked Identity And API Rate Limit Checks
        orderKey = (localID, clientOrderID)
        tracker  = self.__binance_createdOrders.get(orderKey)
        if tracker is not None and (tracker['localID'] != localID or tracker['positionSymbol'] != positionSymbol):
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER',
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'ORDERSTATEUNKNOWN', 'errorMessage': 'Order identity mismatch: the tracked order does not match the requested account and symbol.'},
                               requestID      = requestID,
                               complete       = True)
            return
        if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_ORDERS, weight = 1, apply = True):
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': 'APIRATELIMITREACHED', 'errorMessage': None},      
                               requestID      = requestID, 
                               complete       = True)
            return
            
        #[6]: Order Cancellation Attempt
        client = self.__binance_client_users[localID]['accountInstance']
        orderResponse = None
        orderResult   = None
        failType      = None
        errorMsg      = None
        matches       = (tracker is not None and tracker['localID'] == localID
                         and tracker['positionSymbol'] == positionSymbol)
        try:
            orderResponse = self.__callREST(client.futures_cancel_order, _stage = 'futures_cancel_order', symbol            = positionSymbol,
                                                        origClientOrderId = clientOrderID)
        except binance.exceptions.BinanceAPIException as e:
            #[6-1]: Order Not Found In The Orderbook - Fetch Its Final State
            if e.code == -2011:
                if not self.__checkAPIRateLimit(limitType = _BINANCE_RATELIMITTYPE_REQUESTWEIGHT, weight = 1, extraOnly = False, apply = True):
                    failType = 'APIRATELIMITREACHED'
                    errorMsg = f"Order Final State Fetch Blocked By API Rate Limit After Cancellation Failure ({e})"
                else:
                    try:
                        orderResponse = self.__callREST(client.futures_get_order, _stage = 'futures_get_order', symbol            = positionSymbol,
                                                                 origClientOrderId = clientOrderID)
                        #Order Still Alive Despite Cancellation Rejection - Treat As Cancellation Failure (Account Will Retry)
                        if orderResponse['status'] in ('NEW', 'PARTIALLY_FILLED'):
                            orderResponse = None
                            failType      = 'APIERROR'
                            errorMsg      = f"Cancellation Rejected But Order Still Open ({e})"
                    except binance.exceptions.BinanceAPIException as e2:
                        if e2.code == -2013: failType = 'ORDERNOTFOUND' #Order Does Not Exist
                        else:                failType = 'APIERROR'
                        errorMsg = f"{e} / Final State Fetch: {e2}"
                    except Exception as e2:
                        failType = 'APIERROR'
                        errorMsg = f"{e} / Final State Fetch: {e2}"
            #[6-2]: Other API Errors
            else:
                failType = 'APIERROR'
                errorMsg = str(e)
        except Exception as e:
            failType = 'APIERROR'
            errorMsg = str(e)

        #[7]: Response Dispatch
        if orderResponse is not None:
            #[7-1]: Response Parsing
            try:
                executedQuantity = float(orderResponse['executedQty'])
                averagePrice     = self.__getValidOrderAveragePrice(orderResponse.get('avgPrice'))
                if averagePrice is None and 0 < executedQuantity:
                    averagePrice = self.__fetchOrderAveragePrice(client         = client, 
                                                                 positionSymbol = positionSymbol, 
                                                                 orderID        = orderResponse['orderId'])
                orderResult = {'clientOrderId':    orderResponse['clientOrderId'],
                               'status':           orderResponse['status'],
                               'type':             orderResponse['type'],
                               'side':             orderResponse['side'],
                               'averagePrice':     averagePrice,
                               'originalQuantity': float(orderResponse['origQty']),
                               'executedQuantity': executedQuantity}
            except Exception as e:
                orderResult = None
                failType    = 'ORDERSTATUSPENDING' if matches else 'ORDERSTATEUNKNOWN'
                errorMsg    = f"Cancellation Response Parsing Failed: {e} / Raw: {orderResponse}"

        #[7-2]: Response
        if orderResponse is not None and orderResult is not None:
            status = orderResult['status']
            executed = orderResult['executedQuantity']
            original = orderResult['originalQuantity']
            if (orderResult['clientOrderId'] != clientOrderID
                    or orderResponse.get('symbol', positionSymbol) != positionSymbol
                    or orderResult['side'] not in ('BUY', 'SELL') or not orderResult['type']
                    or (matches and 'orderIdentity' in tracker and tracker['orderIdentity'] != (orderResult['side'], orderResult['type'], original))
                    or status not in _BINANCE_ORDERSTATUS_INTERPRETATION):
                failType = 'ORDERSTATUSPENDING' if matches else 'ORDERSTATEUNKNOWN'
            elif (not math.isfinite(original)
                  or not (0 <= executed <= original)
                  or (status == 'FILLED' and executed != original)
                  or (matches and executed < tracker.get('observedExecutedQuantity', tracker['lastExecutedQuantity']))):
                failType = 'ORDERSTATUSPENDING' if matches else 'ORDERSTATEUNKNOWN'
            elif status in ('NEW', 'PARTIALLY_FILLED'):
                failType = 'APIERROR'
            elif status == 'PENDING_CANCEL' or (0 < orderResult['executedQuantity'] and orderResult['averagePrice'] is None):
                if matches:
                    tracker['cancellationPending'] = True
                    tracker['observedExecutedQuantity'] = max(executed, tracker.get('observedExecutedQuantity', 0.0))
                    failType = 'ORDERSTATUSPENDING'
                else:
                    failType = 'ORDERSTATEUNKNOWN'
            if failType is not None:
                orderResult = None
                errorMsg = 'Cancellation final state is not confirmed.'

        if orderResult is None and failType == 'ORDERNOTFOUND':
            failType = 'ORDERSTATUSPENDING' if matches else 'ORDERSTATEUNKNOWN'
        if failType == 'ORDERSTATUSPENDING':
            tracker['cancellationPending'] = True

        if orderResponse is not None and orderResult is not None:
            closedCreateRequestID = None
            if matches:
                self.__binance_createdOrders.pop(orderKey, None)
                closedCreateRequestID = tracker['IPCRID']
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID':        localID, 
                                                 'positionSymbol': positionSymbol, 
                                                 'responseOn':     'CANCELORDER', 
                                                 'closedCreateRequestID': closedCreateRequestID,
                                                 'result':         True,
                                                 'orderResult':    orderResult,
                                                 'failType':       None,
                                                 'errorMessage':   None},
                               requestID = requestID, 
                               complete  = True)
        else: 
            self.ipcA.sendFARR(targetProcess  = 'TRADEMANAGER', 
                               functionResult = {'localID': localID, 'positionSymbol': positionSymbol, 'responseOn': 'CANCELORDER', 'result': False, 'orderResult': None, 'failType': failType, 'errorMessage': errorMsg}, 
                               requestID      = requestID, 
                               complete       = True)





    #<#COMMON#>
    def __far_registerStreamSubscription(self, requester, subscriptionID, currencySymbol, paperTiming = False, earlyAggTradeClose = False):
        # Guarded Actual And Confirmed-Empty Closures Serve Every Live Analyzer.
        earlyAggTradeClose = earlyAggTradeClose or requester.startswith('ANALYZER')
        #[1]: Data Formatting
        if currencySymbol not in self.__binance_TWM_StreamingData:
            self.__initializeStreamingDataForSymbol(symbol = currencySymbol)
        sd = self.__binance_TWM_StreamingData[currencySymbol]

        for existing in sd['subscriptions']:
            if existing['subscriber'] == requester and existing['subscriptionID'] == subscriptionID:
                if paperTiming:
                    existing['paperTiming'] = True
                if earlyAggTradeClose:
                    if 'paperNoTradeRegisteredTS' not in existing:
                        existing['paperNoTradeRegisteredTS'] = int(time.time()//60)*60
                    existing['earlyAggTradeClose'] = True
                return

        #[2}: Subscription
        if subscriptionID is None:
            fID_kline    = 'onKlineStreamReceival'
            fID_depth    = 'onDepthStreamReceival'
            fID_aggTrade = 'onAggTradeStreamReceival'
            fID_metric   = 'onMetricStreamReceival'
        else:
            fID_kline    = f'onKlineStreamReceival_{subscriptionID}'
            fID_depth    = f'onDepthStreamReceival_{subscriptionID}'
            fID_aggTrade = f'onAggTradeStreamReceival_{subscriptionID}'
            fID_metric   = f'onMetricStreamReceival_{subscriptionID}'
        subscription = {'subscriber':     requester,
                        'subscriptionID': subscriptionID,
                        'fID_kline':      fID_kline,
                        'fID_depth':      fID_depth,
                        'fID_aggTrade':   fID_aggTrade,
                        'fID_metric':     fID_metric,
                        'closedOnly':     False,
                        'paperTiming':    bool(paperTiming),
                        'earlyAggTradeClose': bool(earlyAggTradeClose)}
        if requester.startswith('ANALYZER'):
            subscription['paperNoTradeRegisteredTS'] = int(time.time()//60)*60
        
        #[3]: Fetch Priority
        subscribers = set(_subscription['subscriber'] for _subscription in sd['subscriptions']) | {requester,}
        subscribers_hasAnalyzer = False
        subscribers_hasGUI      = False
        for subscriber in subscribers:
            if   subscriber.startswith('ANALYZER'): subscribers_hasAnalyzer = True
            elif subscriber == 'GUI':               subscribers_hasGUI      = True
        if   subscribers_hasAnalyzer: newFetchPriority = 0
        elif subscribers_hasGUI:      newFetchPriority = 1
        else:                         newFetchPriority = 2
        if currencySymbol in self.__binance_fetchRequests_SymbolsByPriority[sd['fetchPriority']]: self.__binance_fetchRequests_SymbolsByPriority[sd['fetchPriority']].remove(currencySymbol)
        if currencySymbol in self.__binance_fetchRequests:                                        self.__binance_fetchRequests_SymbolsByPriority[newFetchPriority].add(currencySymbol)

        #[4]: Finally
        sd['subscriptions'].append(subscription)
        sd['fetchPriority'] = newFetchPriority

        #[5]: Initial Stream
        ipca_sendFAR = self.ipcA.sendFAR
        for dataType, meta in _BINANCE_TWM_ANNOUNCE_META.items():
            li = sd[meta['container']]['lastInterval']
            if li is None:
                continue
            far_fParams = {'symbol':         currencySymbol, 
                           meta['paramKey']: tuple(li)}
            phase = sum(currencySymbol.encode('utf-8')) % 5
            if li[meta['closedIdx']] and li[0] % 300 == phase*60:
                far_fParams = _sampledStreamParams(far_fParams, subscription, currencySymbol, li[0], phase, dataType)
            ipca_sendFAR(targetProcess  = requester, 
                         functionID     = subscription[meta['fID']], 
                         functionParams = far_fParams, 
                         farrHandler    = None)
            if dataType == 'aggTrade':
                self.__recordPaperAggTradeClose(sd, subscription, li)
    
    def __far_unregisterStreamSubscription(self, requester, subscriptionID, currencySymbol):
        #[1]: Subscription Check
        if currencySymbol not in self.__binance_TWM_StreamingData:
            return

        #[2]: Instance
        sd = self.__binance_TWM_StreamingData[currencySymbol]

        #[3]: Subscription Search & Removal
        sd['subscriptions'][:] = [subscription for subscription in sd['subscriptions']
                                   if (subscription['subscriber'], subscription['subscriptionID']) != (requester, subscriptionID)]

        #[4]: Fetch Priority Re-evalution (If needed)
        subscribers = set(_subscription['subscriber'] for _subscription in sd['subscriptions'])
        subscribers_hasAnalyzer = False
        subscribers_hasGUI      = False
        for subscriber in subscribers:
            if   subscriber.startswith('ANALYZER'): subscribers_hasAnalyzer = True
            elif subscriber == 'GUI':               subscribers_hasGUI      = True
        if   subscribers_hasAnalyzer: newFetchPriority = 0
        elif subscribers_hasGUI:      newFetchPriority = 1
        else:                         newFetchPriority = 2
        if currencySymbol in self.__binance_fetchRequests_SymbolsByPriority[sd['fetchPriority']]: self.__binance_fetchRequests_SymbolsByPriority[sd['fetchPriority']].remove(currencySymbol)
        if currencySymbol in self.__binance_fetchRequests:                                        self.__binance_fetchRequests_SymbolsByPriority[newFetchPriority].add(currencySymbol)

        #[5]: Finally
        sd['fetchPriority'] = newFetchPriority

    def __far_cleanupAnalyzerSubscriptions(self, requester, requestID = None, analyzerProcess = None):
        # IPC supplies a positional request ID only for calls expecting a response.
        # Preserve the existing direct (requester, analyzerProcess) call form.
        if analyzerProcess is None and isinstance(requestID, str):
            analyzerProcess, requestID = requestID, None
        if requester != 'TRADEMANAGER' or not isinstance(analyzerProcess, str) or not analyzerProcess.startswith('ANALYZER') or not analyzerProcess[8:].isdigit():
            return {'result': False, 'message': 'Invalid Analyzer cleanup request'}
        for symbol, sd in self.__binance_TWM_StreamingData.items():
            subscriptionIDs = {subscription['subscriptionID'] for subscription in sd['subscriptions']
                               if subscription['subscriber'] == analyzerProcess}
            for subscriptionID in subscriptionIDs:
                self.__far_unregisterStreamSubscription(analyzerProcess, subscriptionID, symbol)
        return {'result': True}
    #FAR Handlers END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
