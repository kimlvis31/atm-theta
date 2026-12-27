#ATM Modules
from common.comm import ipc
from common import diagnostics as diagnostics
from common.market_analysis import analyzers
from common.market_analysis.analysis_order import validateAnalysisModel, CombinedAnalysis, getHistoryTimestamp
from common.market_data import aggregators
import auxiliaries
from common.neural_networks.model_registry import getInferenceModel
from common.neural_networks.model_store import loadInferenceData
from live.core.market_analysis.analyzer_pool import configurePendingCPUInference
import constants

#Python Modules
import time
import termcolor
import threading
import uuid
from collections import deque
from copy import deepcopy
from contextlib import nullcontext


def _diagnosticsEnabled():
    try:
        return diagnostics.enabled()
    except Exception:
        return False


def _diagnostic(name, value = 1, **tags):
    try:
        if diagnostics.enabled():
            diagnostics.observe(name, value, **tags)
    except Exception:
        pass


def _trace(symbol, opened, analysis = None):
    try:
        return diagnostics.trace_id(symbol, opened, analysis) if diagnostics.enabled() else None
    except Exception:
        return None

#External Constants
_IPC_THREADTYPE_MT         = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT         = ipc._THREADTYPE_AT
_IPC_PRD_INVALIDADDRESS    = ipc._PRD_INVALIDADDRESS
_IPC_FAR_INVALIDFUNCTIONID = ipc._FAR_INVALIDFUNCTIONID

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
DEPTHBINS = constants.DEPTHBINS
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
STATUS_WAITINGSTREAM        = 1
STATUS_WAITINGDATAAVAILABLE = 2
STATUS_QUEUED               = 3
STATUS_FETCHING             = 4
STATUS_INITIALANALYZING     = 5
STATUS_ANALYZING            = 6
STATUS_ERROR                = 7

_STREAMCONTINUITY_REVERSE = 0
_STREAMCONTINUITY_NORMAL  = 1
_STREAMCONTINUITY_FUTURE  = 2
_DATAFETCHCHUNKSIZE       = 43_200
_AGGREGATIONCHUNKSIZE     = 14_400
_ANALYSISCHUNKSIZE        = 1_440
_FETCHREQUESTTIMEOUT_S    = 30.0



_MARKETDATA_SCALARTYPES = (type(None), bool, int, float, complex, str, bytes)


def _snapshotMarketRow(row):
    #[1]: Flat numeric rows use a shallow container copy; nested values are owned too.
    if type(row) in (list, tuple):
        snapshot = list(row)
        if any(type(value) not in _MARKETDATA_SCALARTYPES for value in snapshot):
            snapshot = deepcopy(snapshot)
        return tuple(snapshot) if type(row) is tuple else snapshot
    return deepcopy(row)


class CurrencyAnalysis:
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, ipcA, currencyAnalysisCode, currencySymbol, currencyAnalysisConfigurationCode, currencyAnalysisConfiguration, path_project, pending = False, generationID = None, inferenceClient = None):
        if type(generationID) is not int or generationID < 1:
            raise ValueError('Invalid analysis generation')
        #[1]: Instances
        self.ipcA         = ipcA
        self.path_project = path_project

        #[2]: Identity
        self.__currencyAnalysisCode              = currencyAnalysisCode
        self.__currencySymbol                    = currencySymbol
        self.__currencyAnalysisConfigurationCode = currencyAnalysisConfigurationCode
        self.__generationID                      = generationID
        self.__currencyAnalysisConfiguration     = deepcopy(currencyAnalysisConfiguration)
        self.__disposed                          = False
        self.__pending                           = pending
        diagnosticMode = _diagnosticsEnabled()
        self.__paperTimings                      = {} if diagnosticMode else None
        self.__diagnosticComputeTotals           = [0, 0, time.perf_counter_ns()+60000000000, 0] if diagnosticMode else None
        self.__nnaObservations                   = {}
        self.__nnaDiagnosticActive               = diagnosticMode
        self.__paperTimingPhase                  = sum(currencySymbol.encode('utf-8')) % 5
        self.__paperEarlyAggTradeCloseTS          = None
        self.__paperNoTradeRanges                = deque()
        self.__paperNoTradeCorrections           = {}
        self.__paperNoTradeQuarantined           = False
        self.__paperLastPublishedTS              = None
        self.__paperReplaySuppressThroughTS      = None
        self.__status                            = STATUS_WAITINGSTREAM
        self.__needQueueAppend                   = False
        self.__inferenceClient                   = inferenceClient
        self.__inferenceOwner                    = f'{currencyAnalysisCode}:{generationID}:{uuid.uuid4().hex}'
        self.__inferenceOwners                   = set()
        self.__dedicatedInference                = False
        self.__analysisWorker                    = None
        self.__analysisWorkerDone                = threading.Event()
        self.__analysisWorkerResult              = None
        self.__analysisWorkerLock                = threading.RLock()
        self.__deferredCalls                     = deque()

        #[3]: Market Data Control
        self.__data_raw           = {target: dict() for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__data_agg           = dict() #{intervalID: {target: dict() for target in ('kline', 'depth', 'aggTrade', 'metric')}}
        self.__data_timestamps    = {'raw': {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}}
        self.__stream             = {target: {'firstStreamOpenTS': None,
                                              'lastStream':        None}
                                     for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__availabilityChecks = {target: [] for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__fetchRequests      = dict()
        self.__aggregators        = {'kline':    aggregators.aggregator_kline,
                                     'depth':    aggregators.aggregator_depth,
                                     'aggTrade': aggregators.aggregator_aggTrade,
                                     'metric':   aggregators.aggregator_metric}
        self.__lastAggregated     = {target: None for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__lastClosedAggregations            = dict() #{intervalID: {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}}
        self.__lastClosedAggregations_timestamps = dict() #{intervalID: {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}}

        #[4]: Analysis Control
        self.__neuralNetworks           = dict()
        self.__analysisParams           = None
        self.__analysisToProcess_sorted = None
        self.__analysisKwargs           = None
        self.__analysisQueue            = deque()
        self.__lastQueuedRawTS          = None

        #[5]: Memory Control
        self.__memCtrl = None

        #[6]: Subscription
        self.__subscribers = dict()
        self.__subscriberTargets = dict()

        #[7]: Currency Information Read
        self.__currencyInfo = deepcopy(self.ipcA.getPRD(processName = 'DATAMANAGER', prdAddress = ('CURRENCIES', currencySymbol)))

        #[8]: Analysis Control Preparation
        self.__initializeAnalysisControl(currencyAnalysisConfiguration = self.__currencyAnalysisConfiguration)

    def __initializeAnalysisControl(self, currencyAnalysisConfiguration):
        mode = currencyAnalysisConfiguration.get('nnaExecutionMode', 'LOCAL')
        if mode not in ('LOCAL', 'DEDICATED'):
            raise ValueError('nnaExecutionMode must be LOCAL or DEDICATED')
        self.__dedicatedInference = mode == 'DEDICATED'
        combined = deepcopy(currencyAnalysisConfiguration.get('combined', {}))
        cac_all = {iID: deepcopy(config) for iID, config in currencyAnalysisConfiguration.items() if iID not in ('combined', 'nnaExecutionMode')}
        self.__combinedEngine = None
        self.__combinedLinearized = {}
        self.__neuralNetworkInputCaches = {}
        self.__engineClock = None
        self.__causalAnalysis = bool(combined)
        self.__causalProcessed = {target: None for target in ('kline', 'depth', 'aggTrade', 'metric')}
        
        #[1]: Analysis Parameters
        func_ccapfcac = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration
        func_filrts   = auxiliaries.formatInvalidLinesReportToString
        aParams_all  = dict()
        invalidFound = False
        iIDs_empty   = set()
        for iID, cac_iID in cac_all.items():
            aParams_iID, invalidLines = func_ccapfcac(cac_iID)
            if invalidLines:
                invalidFound = True
                invalidLines_str = func_filrts(invalidLines = invalidLines)
                print(termcolor.colored((f"[ANALYSIS {self.__currencyAnalysisCode}] Invalid Lines Detected In Interval '{iID}' While Attempting To Add Currency Analysis."+invalidLines_str), 'light_red'))
            elif aParams_iID or combined:
                aParams_all[iID] = aParams_iID
            else:
                iIDs_empty.add(iID)
        self.__analysisParams = aParams_all
        if invalidFound:
            self.__updateStatus(status = STATUS_ERROR)
        for iID_empty in iIDs_empty:
            del cac_all[iID_empty]

        #[2]: Analysis To Process Sorted
        aGenOrder = analyzers.ANALYSIS_GENERATIONORDER
        atp_sorted_all = dict()
        for iID, aParams_iID in aParams_all.items():
            atp_sorted_iID = []
            for aType in aGenOrder:
                atp_sorted_iID += [(aType, aCode) for aCode in aParams_iID if aCode[:len(aType)] == aType]
            atp_sorted_all[iID] = atp_sorted_iID
        self.__analysisToProcess_sorted = atp_sorted_all

        #[3]: Data Containers
        dAgg = self.__data_agg
        dTSs = self.__data_timestamps
        lcas = self.__lastClosedAggregations
        lTSs = self.__lastClosedAggregations_timestamps
        for iID, aParams_iID in aParams_all.items():
            dAgg[iID] = {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}
            dTSs[iID] = {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}
            lcas[iID] = {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}
            lTSs[iID] = {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}
            dAgg_iID = dAgg[iID]
            dTSs_iID = dTSs[iID]
            for aCode in aParams_iID:
                dAgg_iID[aCode] = dict()
                dTSs_iID[aCode] = deque()

        #[4]: Neural Network Codes
        nns = {params['nnCode']: None for values in aParams_all.values()
               for code, params in values.items() if code.startswith('NNA')}
        for params in combined.values():
            if params.get('analysisType') == 'NNA':
                nns[params['nnCode']] = None
        self.__neuralNetworks = nns

        #[5]: Required Minimum Data Length Determination
        mc = dict()
        for iID, cac_iID in cac_all.items():
            #Find Maximum Market Data Reference Length
            mmdrl = 1
            for am in analyzers.ANALYSES.values():
                mmdrl = max(mmdrl,
                            am['FN_GET_MMDRL'](cac_iID = cac_iID))
            #Record
            mc[iID] = {'minCompleteAnalysis':          max(cac_iID['NI_MinCompleteAnalysis'], 1),
                       'analysisDisplayLength':        max(cac_iID['NI_NAnalysisToDisplay'],  2),
                       'maxMarketDataReferenceLength': mmdrl}
        self.__memCtrl = mc

        #[6]: Load persisted inference models in the selected execution mode.
        if nns and self.__status != STATUS_ERROR:
            self.__loadNeuralNetworks()
        if self.__status != STATUS_ERROR and self.__causalAnalysis:
            try:
                self.__combinedEngine = CombinedAnalysis(combined, aParams_all, nns, analyzers.COMBINED_ANALYSES)
                requirements = self.__combinedEngine.retention
                for iID, memory in mc.items():
                    required = max(memory['maxMarketDataReferenceLength'], requirements['base'].get(iID, 0))
                    for code, length in requirements['analysis'].get(iID, {}).items():
                        module = analyzers.ANALYSES.get(code.split('_')[0])
                        warmup = module['FN_GET_MMDRL'](cac_iID = cac_all[iID]) if module else memory['maxMarketDataReferenceLength']
                        required = max(required, warmup+length-1)
                    memory['maxMarketDataReferenceLength'] = required
            except Exception as error:
                print(termcolor.colored(f'[ANALYZER] Unable to prepare combined analysis: {error}', 'light_red'))
                self.__updateStatus(status = STATUS_ERROR)

    def isPreparationValid(self):
        return not self.__disposed and self.__status != STATUS_ERROR

    def activate(self, refresh = True, announce = True):
        if refresh:
            self.__currencyInfo = deepcopy(self.ipcA.getPRD(processName = 'DATAMANAGER', prdAddress = ('CURRENCIES', self.__currencySymbol)))
        self.__pending = False
        if announce:
            self.__updateStatus(status = self.__status)

    def dispose(self):
        #[1]: Stop detached instances and ignore outstanding fetch responses.
        with self.__analysisWorkerLock:
            self.__disposed = True
            self.__deferredCalls.clear()
            if self.__analysisWorker is not None and not self.__analysisWorkerDone.is_set():
                return
            self.__resetSubscribers()
            self.__releaseWork()

    def __cancelFetchRequests(self):
        for requestID, request in tuple(self.__fetchRequests.items()):
            if not request.get('complete', False):
                self.ipcA.cancelFAR(requestID)
        self.__fetchRequests.clear()

    def __resetSubscribers(self):
        targets = self.__subscriberTargets
        for dRecv, subRequestID in tuple(self.__subscribers):
            self.ipcA.sendFAR(targetProcess = targets.get((dRecv, subRequestID), 'GUI'),
                              functionID = dRecv,
                              functionParams = {'currencyAnalysisCode': self.__currencyAnalysisCode,
                                                'subRequestID': subRequestID, 'data_agg': None},
                              farrHandler = None)
        self.__subscribers.clear()
        targets.clear()

    def __flushAnalysisDiagnostics(self, now_ns = None):
        totals = getattr(self, '_CurrencyAnalysis__diagnosticComputeTotals', None)
        if totals is None or not totals[0]:
            return
        _diagnostic('analysis_rows_generated', totals[0], stage = 'minute_total')
        _diagnostic('analysis_compute_wall_ms', totals[1]/1e6, stage = 'minute_total')
        _diagnostic('analysis_dispatch_attempts', totals[3], stage = 'minute_total')
        self.__diagnosticComputeTotals = [0, 0, (time.perf_counter_ns() if now_ns is None else now_ns)+60000000000, 0]

    def __releaseWork(self):
        self.__flushAnalysisDiagnostics()
        if self.__paperTimings is not None:
            self.__paperTimings.clear()
        self.__paperEarlyAggTradeCloseTS = None
        self.__paperNoTradeRanges.clear()
        self.__paperNoTradeCorrections.clear()
        self.__paperNoTradeQuarantined = False
        self.__paperLastPublishedTS = None
        self.__paperReplaySuppressThroughTS = None
        self.__cancelFetchRequests()
        self.__analysisQueue.clear()
        self.__needQueueAppend = False
        for containers in (self.__data_raw, self.__data_agg, self.__data_timestamps,
                           self.__availabilityChecks, self.__lastClosedAggregations,
                           self.__lastClosedAggregations_timestamps):
            for container in containers.values():
                container.clear()
        for state in self.__stream.values():
            state['lastStream'] = None
        self.__neuralNetworks.clear()
        self.__nnaObservations.clear()
        self.__analysisKwargs = None
        self.__neuralNetworkInputCaches = {}
        self.__combinedEngine = None
        self.__combinedLinearized = {}
        if self.__dedicatedInference and self.__inferenceClient is not None:
            for owner in tuple(self.__inferenceOwners):
                self.__inferenceClient.release(owner)
                self.__inferenceOwners.discard(owner)

    def getCurrencySymbol(self):
        return self.__currencySymbol

    def getGenerationID(self):
        return self.__generationID

    def isDisposed(self):
        return self.__disposed

    def getConfigurationCode(self):
        return self.__currencyAnalysisConfigurationCode

    def onCurrencyUpdate(self, currencyInfo):
        if self.__disposed:
            return
        if self.__analysisWorker is not None:
            self.__deferMutation(self.onCurrencyUpdate, deepcopy(currencyInfo))
            return
        #[1]: Currency Info Update
        self.__currencyInfo = deepcopy(currencyInfo)

        #[2]: If Waiting Data Available, Check Data Availability And Move to Queued Status If So.
        if self.__status == STATUS_WAITINGDATAAVAILABLE:
            if self.__checkDataAvailable(): self.__updateStatus(status = STATUS_QUEUED)

    def __loadNeuralNetworks(self):
        #[1]: Use the same saved topology and connections as Research.
        nns = self.__neuralNetworks
        mc  = self.__memCtrl
        versionTwoCodes = set()
        try:
            for neuralNetworkCode in nns:
                if self.__dedicatedInference:
                    if self.__inferenceClient is None:
                        raise ValueError('Dedicated inference service is unavailable')
                    owner = self.__inferenceOwner + ':' + neuralNetworkCode
                    self.__inferenceOwners.add(owner)
                    nn, formatVersion = self.__inferenceClient.load(neuralNetworkCode, owner)
                else:
                    configurePendingCPUInference()
                    modelData = loadInferenceData(self.path_project, neuralNetworkCode)
                    if modelData is None:
                        raise ValueError(f"Saved neural network '{neuralNetworkCode}' was not found")
                    validateAnalysisModel(modelData)
                    formatVersion = modelData['formatVersion']
                    nn = getInferenceModel(self.path_project, neuralNetworkCode, modelData)
                if formatVersion == 2:
                    self.__causalAnalysis = True
                    versionTwoCodes.add(neuralNetworkCode)
                nns[neuralNetworkCode] = nn
                _diagnostic('nna_model_load', stage = 'loaded', symbol = self.__currencySymbol,
                            trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))
        except Exception as error:
            _diagnostic('nna_model_load', stage = 'failed', reason = type(error).__name__,
                        symbol = self.__currencySymbol, trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))
            print(termcolor.colored(f"[ANALYZER] Unable to load saved neural network '{neuralNetworkCode}': {error}", 'light_red'))
            self.__updateStatus(status = STATUS_ERROR)
            return

        #[6]: Target Intervals
        iIDs_applied = dict()
        for iID, aParams_iID in self.__analysisParams.items():
            for aCode, aParams_iID_aCode in aParams_iID.items():
                if not aCode.startswith('NNA'): continue
                nnCode = aParams_iID_aCode['nnCode']
                if nnCode not in iIDs_applied: 
                    iIDs_applied[nnCode] = set()
                iIDs_applied[nnCode].add(iID)

        #[7]: Update Maximum Market Data Reference Length
        for nnCode, iIDs in iIDs_applied.items():
            if nnCode in versionTwoCodes:
                continue
            nn_refLen = nns[nnCode].getNKlines()
            for iID in iIDs:
                mc_iID = mc[iID]
                mc_iID['maxMarketDataReferenceLength'] = max(mc_iID['maxMarketDataReferenceLength'], nn_refLen)

        #[8]: Status Update
        self.__updateStatus(status = STATUS_WAITINGSTREAM)

    def __observeNNA(self, key, model, inputStatus, outputStatus):
        state = {'input': inputStatus, 'output': outputStatus,
                 'model': 'loaded' if model is not None else 'unknown'}
        previous = self.__nnaObservations.get(key)
        self.__nnaObservations[key] = state
        if previous != state:
            _diagnostic('nna_input_state', stage = inputStatus, symbol = self.__currencySymbol,
                        code = key, trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))
            _diagnostic('nna_output_state', stage = outputStatus, symbol = self.__currencySymbol,
                        code = key, trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))

    def __observeCombinedNNA(self, model, inputStatus, outputStatus):
        for code, settings in self.__currencyAnalysisConfiguration.get('combined', {}).items():
            if settings.get('analysisType') == 'NNA' and self.__neuralNetworks.get(settings.get('nnCode')) is model:
                self.__observeNNA('combined_' + code + '_NNA', model, inputStatus, outputStatus)

    def addSubscriber(self, subscriber, requestID, targetProcess = 'GUI'):
        if self.__disposed:
            return None
        if self.__deferMutation(self.addSubscriber, subscriber, requestID, targetProcess):
            return {'currencyAnalysisCode': self.__currencyAnalysisCode, 'analysisParams': self.__analysisParams}
        #[1]: Instance
        subs = self.__subscribers

        #[2]: Subscriber Update
        subs[(subscriber, requestID)] = None
        self.__subscriberTargets[(subscriber, requestID)] = targetProcess
        
        #[3]: Analysis Parameters Return
        return {'currencyAnalysisCode': self.__currencyAnalysisCode,
                'analysisParams':       self.__analysisParams}

    def removeSubscriber(self, subscriber, subRequestID):
        if self.__disposed or self.__deferMutation(self.removeSubscriber, subscriber, subRequestID):
            return
        #[1]: Instance
        subs = self.__subscribers

        #[2]: Subscriber Update
        subID = (subscriber, subRequestID)
        if subID in subs:
            del subs[subID]
        self.__subscriberTargets.pop(subID, None)

    def isBusy(self):
        if self.__analysisWorker is not None:
            return False
        return (0 < len(self.__analysisQueue))

    def isRunning(self):
        return (self.__status == STATUS_ANALYZING)

    def hasPreparationFinished(self):
        return self.__status in (STATUS_ANALYZING, STATUS_ERROR) or self.__disposed

    def needQueueAppend(self):
        need = self.__needQueueAppend
        self.__needQueueAppend = False
        return need

    def process(self, allowPrep):
        if not getattr(self, '_CurrencyAnalysis__dedicatedInference', False):
            return self.__processSynchronous(allowPrep)
        if self.__disposed:
            return None
        result = None
        if self.__analysisWorker is not None:
            if not self.__analysisWorkerDone.is_set():
                return None
            self.__analysisWorker.join()
            self.__analysisWorker = None
            result = self.__analysisWorkerResult
        while self.__deferredCalls and not self.__disposed:
            function, args = self.__deferredCalls.popleft()
            function(*args)
        if self.__disposed or self.__status == STATUS_ERROR:
            return result
        if self.__status in (STATUS_ANALYZING, STATUS_INITIALANALYZING):
            engine = self.__combinedEngine
            if self.__status == STATUS_ANALYZING and not self.__analysisQueue and not (engine is not None and engine.isDue(time.time())):
                return result
            self.__analysisWorkerResult = None
            self.__analysisWorkerDone.clear()
            self.__analysisWorker = threading.Thread(target = self.__runAnalysisWorker, args = (allowPrep,), daemon = True)
            self.__analysisWorker.start()
            return result
        return self.__processSynchronous(allowPrep)

    def __deferMutation(self, function, *args):
        # The Analyzer thread retains arrival order while this CA waits on inference.
        if self.__analysisWorker is not None:
            if not self.__deferredCalls:
                _diagnostic('analysis_deferred_queue_started', stage = 'dedicated_inference')
            self.__deferredCalls.append((function, args))
            return True
        return False

    def __sendAnalysisFAR(self, **parameters):
        # Disposal and dispatch share one short lock; inference never owns it.
        with self.__analysisWorkerLock:
            if not self.__disposed:
                params = parameters.get('functionParams', {})
                isAnalysis = parameters.get('functionID') == 'onAnalysisGeneration'
                if self.__paperNoTradeQuarantined and (isAnalysis or 'data_agg' in params):
                    _diagnostic('analysis_dispatch_suppressed', reason = 'quarantined')
                    return
                if isAnalysis:
                    timestamp = params['linearizedAnalysis']['OPENTIME']
                    suppressThrough = self.__paperReplaySuppressThroughTS
                    if suppressThrough is not None and timestamp <= suppressThrough:
                        _diagnostic('analysis_dispatch_suppressed', reason = 'replay_duplicate')
                        return
                    self.__paperLastPublishedTS = timestamp
                    totals = getattr(self, '_CurrencyAnalysis__diagnosticComputeTotals', None)
                    if totals is not None:
                        totals[3] += 1
                return self.ipcA.sendFAR(**parameters)

    def __runAnalysisWorker(self, allowPrep):
        try:
            self.__analysisWorkerResult = self.__processSynchronous(allowPrep)
        except Exception as error:
            _diagnostic('analysis_errors', stage = 'worker', reason = type(error).__name__)
            print(termcolor.colored(f'[ANALYZER] Dedicated analysis failed for {self.__currencyAnalysisCode}: {error}', 'light_red'))
            if not self.__disposed:
                self.__updateStatus(status = STATUS_ERROR)
        finally:
            with self.__analysisWorkerLock:
                try:
                    if self.__disposed:
                        self.__resetSubscribers()
                        self.__releaseWork()
                finally:
                    self.__analysisWorkerDone.set()

    def __processSynchronous(self, allowPrep):
        if self.__disposed:
            return None
        #[1]: Instances
        status = self.__status

        #[2]: Status-Dependent Handling
        aGenTime_ns = None

        #---[3-1]: Analyzing
        if status == STATUS_ANALYZING:
            _, aGenTime_ns = self.__analyzeData()
            engine = getattr(self, '_CurrencyAnalysis__combinedEngine', None)
            if engine is not None and not self.__analysisQueue and engine.isDue(time.time()):
                now = max(self.__engineClock or 0, time.time())
                self.__combinedLinearized = engine.flush(now)
                self.__engineClock = now
                self.__dispatchCombinedUpdate()

        #---[3-2]: Queued - This Means Waiting For Other Currency Analysis To Complete Their Preparations, So This Can Start Fetching Market Data
        elif status == STATUS_QUEUED:
            if allowPrep:
                acs = self.__availabilityChecks
                frs = self.__fetchRequests
                func_gnitt   = auxiliaries.getNextIntervalTickTimestamp
                func_sendFAR = self.__sendAnalysisFAR
                for t in ('kline', 'depth', 'aggTrade', 'metric'):
                    for aCheck_beg, aCheck_end in acs[t]:
                        chunkBeg = aCheck_beg
                        while chunkBeg <= aCheck_end:
                            chunkEnd_max = func_gnitt(intervalID = KLINTERVAL, timestamp = chunkBeg, nTicks = _DATAFETCHCHUNKSIZE)-1
                            chunkEnd_eff = min(chunkEnd_max, aCheck_end)
                            rID = func_sendFAR(targetProcess  = 'DATAMANAGER',
                                               functionID     = 'fetchMarketData',
                                               functionParams = {'symbol':     self.__currencySymbol,
                                                                 'target':     t,
                                                                 'fetchRange': (chunkBeg, chunkEnd_eff)},
                                               farrHandler    = self.__onFetchRequestResponse_FARR)
                            if rID is None:
                                self.__updateStatus(status = STATUS_ERROR)
                                return None
                            frs[rID] = {'target':            t,
                                        'fetchRequestRange': (chunkBeg, chunkEnd_eff),
                                        'fetchedRange':      None,
                                        'complete':          False,
                                        'deadline':          time.monotonic() + _FETCHREQUESTTIMEOUT_S}
                            chunkBeg = chunkEnd_eff+1
                    acs[t].clear()
                if frs: self.__updateStatus(status = STATUS_FETCHING)
                else:   self.__updateStatus(status = STATUS_INITIALANALYZING)

        elif status == STATUS_FETCHING:
            if any(not request['complete'] and time.monotonic() >= request['deadline']
                   for request in self.__fetchRequests.values()):
                self.__updateStatus(status = STATUS_ERROR)

        #---[3-3]: Initial Analyzing
        elif status == STATUS_INITIALANALYZING:
            #[3-3-1]: Aggregation
            allAggComplete = True
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                allAggComplete = self.__aggregateData(target = target)
                if not allAggComplete: break
            #[3-3-2]: Analysis
            allAnalysisComplete = False
            if allAggComplete: 
                allAnalysisComplete, _ = self.__analyzeData()
            #[3-3-3]: Status Update
            if allAnalysisComplete:
                self.__updateStatus(status = STATUS_ANALYZING)

        #[3]: Return Analysis Generation Time
        return aGenTime_ns

    def restart(self, currencyAnalysisConfiguration):
        if self.__analysisWorker is not None:
            self.__deferMutation(self.restart, deepcopy(currencyAnalysisConfiguration))
            return
        _diagnostic('analysis_restarts', stage = 'currency_analysis')
        self.__cancelFetchRequests()
        self.__resetSubscribers()
        self.__releaseWork()
        self.__needQueueAppend = False
        #[1]: State Reset
        self.__data_raw                          = {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__data_agg                          = dict()
        self.__data_timestamps                   = {'raw': {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}}
        self.__stream                            = {target: {'firstStreamOpenTS': None, 'lastStream': None} for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__availabilityChecks                = {target: [] for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__fetchRequests                     = dict()
        self.__lastAggregated                    = {target: None for target in ('kline', 'depth', 'aggTrade', 'metric')}
        self.__lastClosedAggregations            = dict()
        self.__lastClosedAggregations_timestamps = dict()
        self.__analysisQueue                     = deque()
        self.__lastQueuedRawTS                   = None
        self.__updateStatus(status = STATUS_WAITINGSTREAM)

        #[2]: Analysis Control Re-initialization
        self.__currencyAnalysisConfiguration = deepcopy(currencyAnalysisConfiguration)
        self.__initializeAnalysisControl(currencyAnalysisConfiguration = self.__currencyAnalysisConfiguration)

    def __paperNoTradeContains(self, timestamp):
        return (timestamp not in self.__paperNoTradeCorrections
                and any(begin <= timestamp <= end for begin, end in self.__paperNoTradeRanges))

    def __recordPaperNoTrade(self, timestamp):
        ranges = self.__paperNoTradeRanges
        if ranges and ranges[-1][1] + KLINTERVAL_S == timestamp:
            ranges[-1] = (ranges[-1][0], timestamp)
        else:
            ranges.append((timestamp, timestamp))
        self.__expirePaperNoTrade(timestamp)

    def __expirePaperNoTrade(self, timestamp):
        ranges = self.__paperNoTradeRanges
        # Retain every quiet range within the existing 24-hour window.
        cutoff = timestamp - 1440 * KLINTERVAL_S
        while ranges and ranges[0][1] < cutoff:
            ranges.popleft()
        if ranges and ranges[0][0] < cutoff:
            ranges[0] = (cutoff, ranges[0][1])
        self.__retirePaperNoTradeCorrections(cutoff)

    def __retirePaperNoTradeCorrections(self, cutoff):
        if self.__paperNoTradeQuarantined:
            return
        processed = self.__causalProcessed['aggTrade'] if self.__combinedEngine is not None else None
        published = self.__paperLastPublishedTS
        raw = self.__data_raw['aggTrade']
        for timestamp, row in tuple(self.__paperNoTradeCorrections.items()):
            # Pending replay/fetch corrections must survive regardless of age.
            # A closed, published correction is removable only after its source
            # raw row and no-trade range have both aged out.
            if (timestamp < cutoff and row[ATINDEX_CLOSED] and timestamp not in raw
                    and published is not None and timestamp <= published
                    and (self.__combinedEngine is None or processed is not None
                         and timestamp <= processed[0])):
                del self.__paperNoTradeCorrections[timestamp]

    def __recoverPaperNoTrade(self, stream):
        timestamp = stream[ATINDEX_OPENTIME]
        _diagnostic('analysis_provisional_correction', trace = _trace(self.__currencySymbol, timestamp, self.__currencyAnalysisCode))
        print(termcolor.colored(f'[ANALYZER] Confirmed no-trade contradicted for {self.__currencyAnalysisCode}, generation {self.__generationID}, aggTrade {timestamp}; reconciling actual data', 'light_red'))
        corrections = dict(self.__paperNoTradeCorrections)
        corrections[timestamp] = _snapshotMarketRow(stream)
        if (self.__status == STATUS_ANALYZING and self.__combinedEngine is not None
                and stream[ATINDEX_CLOSED]
                and (self.__causalProcessed['aggTrade'] is None or self.__causalProcessed['aggTrade'][0] < timestamp)):
            # Causal aggregation does not consume rows until replay. Its queued row can
            # be replaced without rolling back ordinary/combined/NNA analysis state.
            self.__paperNoTradeCorrections = corrections
            self.__data_raw['aggTrade'][timestamp] = _snapshotMarketRow(stream)
            if self.__stream['aggTrade']['lastStream'][0] == timestamp:
                self.__stream['aggTrade']['lastStream'] = (timestamp, stream[ATINDEX_CLOSED])
            self.__paperNoTradeQuarantined = False
            return
        seeds = {}
        for target, control in self.__stream.items():
            if control['lastStream'] is not None:
                row = self.__data_raw[target].get(control['lastStream'][0])
                if row is not None:
                    seeds[target] = _snapshotMarketRow(row)
        seeds['aggTrade'] = _snapshotMarketRow(stream)
        ranges = deque(self.__paperNoTradeRanges)
        published = self.__paperLastPublishedTS
        suppressThrough = self.__paperReplaySuppressThroughTS
        if published is not None:
            suppressThrough = published if suppressThrough is None else max(suppressThrough, published)
        subscribers, targets = dict(self.__subscribers), dict(self.__subscriberTargets)
        self.__subscribers.clear()
        self.__subscriberTargets.clear()
        self.restart(self.__currencyAnalysisConfiguration)
        self.__subscribers.update(subscribers)
        self.__subscriberTargets.update(targets)
        self.__paperNoTradeRanges = ranges
        self.__paperNoTradeCorrections = corrections
        self.__paperNoTradeQuarantined = True
        self.__paperLastPublishedTS = published
        self.__paperReplaySuppressThroughTS = suppressThrough
        for target, row in seeds.items():
            # Reuse the normal availability/fetch preparation without provisional startup data.
            self.onDataStreamReceival(target, row)

    def onDataStreamReceival(self, target, stream, apiSent_ns = None, analyzerReceived_ns = None, paperEarlyClose = False, confirmedNoTrade = False):
        #[1]: Error Raised Check
        if self.__disposed or self.__status == STATUS_ERROR:
            return
        # Detect before worker deferral and reverse/early-close rejection. The same lock
        # prevents a worker dispatch from escaping after the contradiction is observed.
        contradiction = False
        if target == 'aggTrade' and not confirmedNoTrade:
            timestamp = stream[ATINDEX_OPENTIME]
            if timestamp in self.__paperNoTradeCorrections and stream[ATINDEX_SOURCE] == FORMATTEDDATATYPE_DUMMY:
                return
            if self.__paperNoTradeContains(timestamp):
                if stream[ATINDEX_SOURCE] == FORMATTEDDATATYPE_DUMMY:
                    if not self.__paperNoTradeQuarantined:
                        return
                if any(value is not None and value != 0 for value in stream[ATINDEX_QUANTITYBUY:ATINDEX_CLOSED]):
                    contradiction = True
                    with self.__analysisWorkerLock:
                        self.__paperNoTradeQuarantined = True
        if self.__analysisWorker is not None:
            self.__deferMutation(self.onDataStreamReceival, target, _snapshotMarketRow(stream), apiSent_ns, analyzerReceived_ns, paperEarlyClose, confirmedNoTrade)
            return
        if contradiction:
            self.__recoverPaperNoTrade(stream)
            return
        if (target == 'aggTrade'
                and stream[ATINDEX_OPENTIME] in self.__paperNoTradeCorrections):
            previousCorrection = self.__paperNoTradeCorrections[stream[ATINDEX_OPENTIME]]
            if not previousCorrection[ATINDEX_CLOSED] or stream[ATINDEX_CLOSED]:
                self.__paperNoTradeCorrections[stream[ATINDEX_OPENTIME]] = _snapshotMarketRow(stream)
        
        #[2]: Instances
        sControl    = self.__stream
        sControl_dt = sControl[target]
        stream_openTime = stream[COMMONDATAINDEXES['openTime'][target]]
        stream_closed   = stream[COMMONDATAINDEXES['closed'][target]]
        paperTimings = self.__paperTimings
        if stream_closed and stream_openTime % 300 == self.__paperTimingPhase*60:
            diagnosticMode = _diagnosticsEnabled()
            if diagnosticMode:
                if paperTimings is None:
                    paperTimings = self.__paperTimings = {}
                if getattr(self, '_CurrencyAnalysis__diagnosticComputeTotals', None) is None:
                    self.__diagnosticComputeTotals = [0, 0, time.perf_counter_ns()+60000000000, 0]
            else:
                paperTimings = self.__paperTimings = None
                self.__diagnosticComputeTotals = None
        if paperEarlyClose and (target != 'aggTrade' or not stream_closed):
            return
        if confirmedNoTrade:
            previous = sControl_dt['lastStream']
            if (not paperEarlyClose or target != 'aggTrade'
                    or self.__status != STATUS_ANALYZING or self.__paperNoTradeQuarantined
                    or not stream_closed or len(stream) != ATINDEX_SOURCE + 1
                    or stream[ATINDEX_SOURCE] != FORMATTEDDATATYPE_DUMMY
                    or any(value is not None for value in stream[ATINDEX_QUANTITYBUY:ATINDEX_CLOSED])
                    or stream[ATINDEX_CLOSETIME] != stream_openTime + KLINTERVAL_S - 1
                    or previous is None or not previous[1] or previous[0] + KLINTERVAL_S != stream_openTime):
                return
        if target == 'aggTrade' and stream_openTime == self.__paperEarlyAggTradeCloseTS:
            _diagnostic('analysis_stream_suppressed', stage = target, reason = 'early_close_duplicate')
            return
        arrival_ns = ((analyzerReceived_ns if type(analyzerReceived_ns) is int else time.perf_counter_ns())
                      if paperTimings is not None and stream_closed
                      and stream_openTime % 300 == self.__paperTimingPhase * 60 else None)
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[3]: Waiting Stream
        if self.__status == STATUS_WAITINGSTREAM:
            #[3-1]: If This Is The First Stream, Record
            if sControl_dt['firstStreamOpenTS'] is None:
                sControl_dt['firstStreamOpenTS'] = stream_openTime
            #[3-2]: Check If All Targets Received Their First Stream
            if not any(sControl[t]['firstStreamOpenTS'] is None for t in ('kline', 'depth', 'aggTrade', 'metric')):
                acs = self.__availabilityChecks
                mc  = self.__memCtrl
                fsoTS_min      = min(sControl[t]['firstStreamOpenTS'] for t in ('kline', 'depth', 'aggTrade', 'metric'))
                fetchBegTS_min = None
                historyTimestamp = getHistoryTimestamp if self.__combinedEngine is not None else func_gnitt
                for iID, mc_iID in mc.items():
                    mca   = mc_iID['minCompleteAnalysis']
                    mmdrl = mc_iID['maxMarketDataReferenceLength']
                    fsoTS_min_agg = func_gnitt(intervalID = iID, timestamp = fsoTS_min,     nTicks = 0)
                    fetchBegTS    = historyTimestamp(intervalID = iID, timestamp = fsoTS_min_agg, nTicks = -(mca+mmdrl-1))
                    if fetchBegTS_min is None or fetchBegTS < fetchBegTS_min: 
                        fetchBegTS_min = fetchBegTS
                engine = self.__combinedEngine
                if engine is not None:
                    rawLength = engine.retention['raw']
                    if rawLength:
                        rawBegin = func_gnitt(intervalID = KLINTERVAL, timestamp = fsoTS_min, nTicks = -(rawLength-1))
                        fetchBegTS_min = rawBegin if fetchBegTS_min is None else min(fetchBegTS_min, rawBegin)
                if fetchBegTS_min is None:
                    fetchBegTS_min = fsoTS_min
                for t in ('kline', 'depth', 'aggTrade', 'metric'):
                    fsoTS = sControl[t]['firstStreamOpenTS']
                    acs[t].append((fetchBegTS_min, fsoTS-1))
                if self.__checkDataAvailable(): self.__updateStatus(status = STATUS_QUEUED)
                else:                           self.__updateStatus(status = STATUS_WAITINGDATAAVAILABLE)

        #[4]: Stream Continuity Check
        discontinuity = _STREAMCONTINUITY_NORMAL
        if sControl_dt['lastStream'] is not None:
            ls_openTS, ls_closed = sControl_dt['lastStream']
            nextOpenTS = func_gnitt(intervalID = KLINTERVAL, timestamp = ls_openTS, nTicks = 1)
            if ls_closed:
                if   stream_openTime <= ls_openTS: discontinuity = _STREAMCONTINUITY_REVERSE
                elif nextOpenTS < stream_openTime: discontinuity = _STREAMCONTINUITY_FUTURE
            else:
                if   stream_openTime <  ls_openTS: discontinuity = _STREAMCONTINUITY_REVERSE
                elif ls_openTS < stream_openTime:  discontinuity = _STREAMCONTINUITY_FUTURE
            if discontinuity == _STREAMCONTINUITY_FUTURE:
                _diagnostic('analysis_stream_gap', stage = target, trace = _trace(self.__currencySymbol, stream_openTime, self.__currencyAnalysisCode))
                if ls_closed: aCheck = (nextOpenTS, stream_openTime-1)
                else:         aCheck = (ls_openTS,  stream_openTime-1)
                self.__availabilityChecks[target].append(aCheck)
                if self.__status != STATUS_WAITINGSTREAM:
                    self.__updateStatus(status = STATUS_WAITINGDATAAVAILABLE)
                        
        #[5]: Data Record
        if discontinuity == _STREAMCONTINUITY_REVERSE:
            _diagnostic('analysis_stream_suppressed', stage = target, reason = 'reordered_or_duplicate')
        if discontinuity != _STREAMCONTINUITY_REVERSE:
            if confirmedNoTrade:
                self.__recordPaperNoTrade(stream_openTime)
            elif paperEarlyClose:
                self.__paperEarlyAggTradeCloseTS = stream_openTime
            #[5-1]: Last Stream Record
            sControl_dt['lastStream'] = (stream_openTime, stream_closed)
            #[5-2]: Raw Data Record
            dRaw_target     = self.__data_raw[target]
            dTSs_raw_target = self.__data_timestamps['raw'][target]
            if stream_openTime not in dRaw_target:
                dTSs_raw_target.append(stream_openTime)
            dRaw_target[stream_openTime] = _snapshotMarketRow(stream)
            if arrival_ns is not None:
                sample = paperTimings.setdefault(stream_openTime, {})
                sample[target] = [arrival_ns, None, apiSent_ns]
            #[5-3]: Aggregation Queue
            if self.__status == STATUS_ANALYZING and discontinuity == _STREAMCONTINUITY_NORMAL:
                self.__aggregateData(target = target)
            if arrival_ns is not None:
                sample[target][1] = time.perf_counter_ns()

    def __checkDataAvailable(self):
        #[1]: Currency Data
        cInfo = self.__currencyInfo
        if cInfo == _IPC_PRD_INVALIDADDRESS or not cInfo:
            return

        #[2]: Availability Check
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            aRanges = cInfo[f'{target}s_availableRanges']
            if not aRanges:
                return False
            for aCheck_beg, aCheck_end in self.__availabilityChecks[target]:
                if not any(((aRange[0] <= aCheck_beg) and (aCheck_end <= aRange[1])) for aRange in aRanges):
                    return False
                
        #[3]: Currency Information Check & Analysis Keyword Arguments Construction
        if not all(cInfo['precisions'][pType] is not None for pType in ('price', 'quantity', 'quote')):
            return False
        aParams_all = self.__analysisParams
        dAgg_all    = self.__data_agg
        aKwargs     = dict()
        for iID in aParams_all:
            dAgg_iID = dAgg_all[iID]
            aKwargs[iID] = {'intervalID':     iID,
                            'precisions':     cInfo['precisions'],
                            'klines':         dAgg_iID['kline'],
                            'depths':         dAgg_iID['depth'],
                            'aggTrades':      dAgg_iID['aggTrade'],
                            'metrics':        dAgg_iID['metric'],
                            'neuralNetworks': self.__neuralNetworks}
        self.__analysisKwargs = aKwargs
                
        #[4]: If Reached Here, All Are Available. Return True.
        return True

    def __onFetchRequestResponse_FARR(self, responder, requestID, functionResult):
        #[1]: Detached or stale fetch responses have no effect.
        if self.__disposed:
            return
        if self.__analysisWorker is not None:
            self.__deferMutation(self.__onFetchRequestResponse_FARR, responder, requestID, deepcopy(functionResult))
            return
        fReq = self.__fetchRequests.get(requestID, None)
        if fReq is None:
            return

        #[2]: Instances
        if (responder != 'DATAMANAGER' or not isinstance(functionResult, dict)
                or functionResult.get('result') != 'SDF'
                or not isinstance(functionResult.get('data'), (tuple, list))
                or not isinstance(functionResult.get('fetchRange'), (tuple, list))
                or len(functionResult['fetchRange']) != 2):
            self.__updateStatus(status = STATUS_ERROR)
            return
        target        = fReq['target']
        fr_data       = functionResult['data']
        fr_fetchRange = functionResult['fetchRange']

        #[4]: Data Record
        dRaw_target = self.__data_raw[target]
        dTSs_raw    = self.__data_timestamps['raw']
        dIdx_openTime = COMMONDATAINDEXES['openTime'][target]
        try:
            for dl in fr_data:
                dl_openTime = dl[dIdx_openTime]
                if dl_openTime not in dRaw_target:
                    dTSs_raw[target].append(dl_openTime)
                correction = self.__paperNoTradeCorrections.get(dl_openTime) if target == 'aggTrade' else None
                dRaw_target[dl_openTime] = _snapshotMarketRow(correction if correction is not None else dl)
        except (TypeError, ValueError, IndexError, KeyError):
            self.__updateStatus(status = STATUS_ERROR)
            return

        #[5]: Completion Check & Fetch Continuation
        fReq['complete']     = True
        fReq['fetchedRange'] = [fr_fetchRange[0], fr_fetchRange[1]]

        #[6]: Status Control
        if all(_fReq['complete'] for _fReq in self.__fetchRequests.values()): 
            for t in ('kline', 'depth', 'aggTrade', 'metric'):
                dTSs_raw[t] = deque(sorted(dTSs_raw[t]))
            self.__fetchRequests.clear()
            self.__updateStatus(status = STATUS_INITIALANALYZING)

    def __aggregateData(self, target):
        #[1]: Instances
        cInfo       = self.__currencyInfo
        dRaw_target = self.__data_raw[target]
        dAgg        = self.__data_agg
        dTSs        = self.__data_timestamps
        dTSs_raw    = dTSs['raw']
        las         = self.__lastAggregated
        lcas        = self.__lastClosedAggregations
        lTSs        = self.__lastClosedAggregations_timestamps
        aggregator  = self.__aggregators[target]
        aQueue      = self.__analysisQueue
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp

        #[2]: Aggregation Begin Timestamp
        la = las[target]
        if la is None:
            aggBeg = dTSs_raw[target][0]
        else:
            la_openTS, la_closed = la
            if la_closed: aggBeg = func_gnitt(intervalID = KLINTERVAL, timestamp = la_openTS, nTicks = 1)
            else:         aggBeg = la_openTS

        #[3]: Aggregation
        dIdx_closed = COMMONDATAINDEXES['closed'][target]
        rawOpenTS   = aggBeg
        aggComplete = True
        count       = 0
        aggTSs      = []
        while rawOpenTS in dRaw_target:
            dl_raw = dRaw_target[rawOpenTS]
            for iID in (() if getattr(self, '_CurrencyAnalysis__causalAnalysis', False) else dAgg):
                #[3-1]: Instances
                dAgg_iID_target = dAgg[iID][target]
                dTSs_iID_target = dTSs[iID][target]
                lcas_iID_target = lcas[iID][target]
                lTSs_iID_target = lTSs[iID][target]
                dl_raw    = dRaw_target[rawOpenTS]
                aggOpenTS = func_gnitt(intervalID = iID, timestamp = rawOpenTS, nTicks = 0)

                #[3-2]: Aggregation
                if aggOpenTS not in dAgg_iID_target: dTSs_iID_target.append(aggOpenTS)
                aggregator(dataRaw        = dRaw_target,
                           dataAgg        = dAgg_iID_target,
                           lastClosedAggs = lcas_iID_target,
                           rawOpenTS      = rawOpenTS,
                           aggOpenTS      = aggOpenTS,
                           aggIntervalID  = iID,
                           precisions     = cInfo['precisions'])
                if aggOpenTS in lcas_iID_target:
                    if not lTSs_iID_target or lTSs_iID_target[-1] != aggOpenTS:
                        lTSs_iID_target.append(aggOpenTS)

                #[3-3]: Count Update
                count += 1

            if getattr(self, '_CurrencyAnalysis__causalAnalysis', False):
                count += max(1, len(dAgg))

            #[3-5]: Tracker Update
            aggTSs.append(rawOpenTS)
            la        = (rawOpenTS, dl_raw[dIdx_closed])
            rawOpenTS = func_gnitt(intervalID = KLINTERVAL, timestamp = rawOpenTS, nTicks = 1)

            #[3-6]: Count Check
            if _AGGREGATIONCHUNKSIZE <= count:
                if rawOpenTS in dRaw_target: 
                    aggComplete = False
                break
        las[target] = la

        #[4]: Analysis Queue Update
        lastQueuedRawTS = self.__lastQueuedRawTS
        for aggTS in aggTSs:
            if lastQueuedRawTS is None:
                if all(las[t] is not None for t in ('kline', 'depth', 'aggTrade', 'metric')):
                    targetTS = max(dTSs_raw[t][0] for t in ('kline', 'depth', 'aggTrade', 'metric'))
                    while targetTS <= aggTS:
                        aQueue.append(targetTS)
                        lastQueuedRawTS = targetTS
                        targetTS = func_gnitt(intervalID = KLINTERVAL, timestamp = targetTS, nTicks = 1)
            else:
                lastAggTS_min = min(las[t][0] for t in ('kline', 'depth', 'aggTrade', 'metric'))
                if aggTS <= lastAggTS_min and (not aQueue or aQueue[-1] != aggTS):
                    aQueue.append(aggTS)
                    lastQueuedRawTS = aggTS
                else:
                    break
        self.__lastQueuedRawTS = lastQueuedRawTS

        #[5]: Return Aggregation Completion
        return aggComplete

    def __replayRaw(self, timestamp):
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            previous = self.__causalProcessed[target]
            if previous is not None and previous[0] == timestamp and previous[1]:
                continue
            row = self.__data_raw[target][timestamp]
            for iID, data in self.__data_agg.items():
                aggTS = func_gnitt(intervalID = iID, timestamp = timestamp, nTicks = 0)
                timestamps = self.__data_timestamps[iID][target]
                if aggTS not in data[target]:
                    timestamps.append(aggTS)
                self.__aggregators[target](dataRaw = self.__data_raw[target], dataAgg = data[target],
                                           lastClosedAggs = self.__lastClosedAggregations[iID][target],
                                           rawOpenTS = timestamp, aggOpenTS = aggTS, aggIntervalID = iID,
                                           precisions = self.__currencyInfo['precisions'])
                closed = self.__lastClosedAggregations_timestamps[iID][target]
                if aggTS in self.__lastClosedAggregations[iID][target] and (not closed or closed[-1] != aggTS):
                    closed.append(aggTS)
            self.__causalProcessed[target] = (timestamp, row[COMMONDATAINDEXES['closed'][target]])

    def __dispatchCombinedUpdate(self):
        # A timer update refreshes subscribers only; it must not repeat account analysis events.
        for (receiver, requestID) in self.__subscribers:
            data = {iID: {target: {} for target in self.__data_agg[iID]} for iID in self.__data_agg}
            data['combined'] = dict(self.__combinedLinearized)
            self.__sendAnalysisFAR(targetProcess = self.__subscriberTargets.get((receiver, requestID), 'GUI'),
                              functionID = receiver,
                              functionParams = {'currencyAnalysisCode': self.__currencyAnalysisCode,
                                                'subRequestID': requestID, 'data_agg': data}, farrHandler = None)

    def __analyzeData(self):
        #[1]: Instances
        dRaw       = self.__data_raw
        dAgg       = self.__data_agg
        dTSs       = self.__data_timestamps
        dTSs_raw   = dTSs['raw']
        lcas       = self.__lastClosedAggregations
        lTSs       = self.__lastClosedAggregations_timestamps
        aParams    = self.__analysisParams
        atp_sorted = self.__analysisToProcess_sorted
        aKwargs    = self.__analysisKwargs
        aQueue     = self.__analysisQueue
        inputCaches = getattr(self, '_CurrencyAnalysis__neuralNetworkInputCaches', {})
        self.__neuralNetworkInputCaches = inputCaches
        caCode     = self.__currencyAnalysisCode
        paperTimings = getattr(self, '_CurrencyAnalysis__paperTimings', None)
        subs       = self.__subscribers
        mc         = self.__memCtrl
        engine = getattr(self, '_CurrencyAnalysis__combinedEngine', None)
        requirements = engine.retention if engine is not None else None
        nnaDiagnostics = _diagnosticsEnabled() and bool(self.__neuralNetworks)
        if nnaDiagnostics != self.__nnaDiagnosticActive:
            self.__nnaObservations.clear()
            self.__nnaDiagnosticActive = nnaDiagnostics
        if nnaDiagnostics:
            from common.neural_networks.features import observeNNA
        historyTimestamp = getHistoryTimestamp if engine is not None else auxiliaries.getNextIntervalTickTimestamp
        func_aGen      = analyzers.analysisGenerator
        func_gnitt     = auxiliaries.getNextIntervalTickTimestamp
        func_lAnalysis = analyzers.linearizeAnalysis
        func_sendFAR   = self.__sendAnalysisFAR

        #[2]: Analysis
        count        = 0
        aTargetTS    = None
        aTime_beg_ns = time.perf_counter_ns()
        while aQueue and not getattr(self, '_CurrencyAnalysis__disposed', False):
            #[2-1]: Queue
            aTargetTS = aQueue.popleft()
            paperSample = paperTimings.get(aTargetTS) if paperTimings is not None else None
            if paperSample is not None and not _diagnosticsEnabled():
                # A queued sample must not attach diagnostics after the channel was disabled.
                paperSample = None
            paperStart_ns = time.perf_counter_ns() if paperSample is not None else None
            if engine is not None:
                self.__replayRaw(aTargetTS)

            #[2-2]: Analysis Generation
            bdRawTS_remove_min = None
            deferredNNA = []
            retention = {}
            updatedIntervals = {}
            for iID in dAgg:
                #[2-2-1]: Instances
                aggTS = func_gnitt(intervalID = iID, timestamp = aTargetTS, nTicks = 0)
                updatedIntervals[iID] = aggTS
                dAgg_iID       = dAgg[iID]
                dTSs_iID       = dTSs[iID]
                lcas_iID       = lcas[iID]
                lTSs_iID       = lTSs[iID]
                aParams_iID    = aParams[iID]
                atp_sorted_iID = atp_sorted[iID]
                aKwargs_iID    = aKwargs[iID]
                mc_iID_adl     = mc[iID]['analysisDisplayLength']

                #[2-2-2]: Analysis Generation
                nAR_keeps    = dict()
                nBD_keep_max = mc_iID_adl
                for aType, aCode in atp_sorted_iID:
                    if aType == 'NNA':
                        deferredNNA.append((iID, aCode))
                        continue
                    dAgg_iID_aCode = dAgg_iID[aCode]
                    dTSs_iID_aCode = dTSs_iID[aCode]
                    if aggTS not in dAgg_iID_aCode:
                        dTSs_iID_aCode.append(aggTS)
                    nAR_keep, nBD_keep = func_aGen(analysisType    = aType,
                                                   timestamp       = aggTS,
                                                   analysisResults = dAgg_iID_aCode,
                                                   **aKwargs_iID,
                                                   **aParams_iID[aCode])
                    nAR_keeps[aCode] = max(mc_iID_adl, nAR_keep)+1 #Add 1 For Re-Analysis
                    if nBD_keep_max < nBD_keep: nBD_keep_max = nBD_keep
                nBD_keep_max += 1 #Add 1 For Re-Analysis
                    
                retention[iID] = [nAR_keeps, nBD_keep_max]

            # Complete every ordinary interval before any neural-network analysis.
            for iID, aCode in deferredNNA:
                aggTS = func_gnitt(intervalID = iID, timestamp = aTargetTS, nTicks = 0)
                results = dAgg[iID][aCode]
                timestamps = dTSs[iID][aCode]
                if aggTS not in results:
                    timestamps.append(aggTS)
                observer = ((lambda model, inputs, output, key=str(iID) + '_' + aCode + '_NNA':
                             self.__observeNNA(key, model, inputs, output)) if nnaDiagnostics else None)
                with observeNNA(observer) if nnaDiagnostics else nullcontext():
                    nAR_keep, nBD_keep = func_aGen(analysisType = 'NNA', timestamp = aggTS,
                                                   analysisResults = results,
                                                   rawTimestamp = aTargetTS, dataRaw = dRaw,
                                                   dataAggregated = dAgg, diagnosticObserver = observer,
                                                   neuralNetworkInputCaches = inputCaches.setdefault(iID, {}),
                                                   **aKwargs[iID], **aParams[iID][aCode])
                retention[iID][0][aCode] = max(mc[iID]['analysisDisplayLength'], nAR_keep)+1
                retention[iID][1] = max(retention[iID][1], nBD_keep+1)

            if engine is not None:
                wallTime = time.time()
                now = max(self.__engineClock or 0, min(wallTime, aTargetTS+60))
                if aTargetTS+60 < wallTime:
                    engine.advanceBefore(now)
                with observeNNA(self.__observeCombinedNNA) if nnaDiagnostics else nullcontext():
                    self.__combinedLinearized = engine.update(aTargetTS, now, dRaw, dAgg, updatedIntervals = updatedIntervals)
                self.__engineClock = now

            if getattr(self, '_CurrencyAnalysis__disposed', False):
                return (False, None)

            for iID, (nAR_keeps, nBD_keep_max) in retention.items():
                if requirements is not None:
                    nBD_keep_max = max(nBD_keep_max, requirements['base'].get(iID, 0)+1)
                    for code, length in requirements['analysis'].get(iID, {}).items():
                        nAR_keeps[code] = max(nAR_keeps[code], length+1)
                aggTS = func_gnitt(intervalID = iID, timestamp = aTargetTS, nTicks = 0)
                dAgg_iID = dAgg[iID]
                dTSs_iID = dTSs[iID]
                lcas_iID = lcas[iID]
                lTSs_iID = lTSs[iID]
                #[2-2-3]: Memory Optimization (Analysis & Aggregated Base Data)
                #---[2-2-3-1]: Analysis
                for aCode, nAr_keep in nAR_keeps.items():
                    arTS_remove_min = historyTimestamp(intervalID = iID, timestamp = aggTS, nTicks = -(nAr_keep-1))-1
                    dAgg_iID_aCode  = dAgg_iID[aCode]
                    dTSs_iID_aCode  = dTSs_iID[aCode]
                    ts_remove       = dTSs_iID_aCode[0]
                    while ts_remove <= arTS_remove_min:
                        dTSs_iID_aCode.popleft()
                        del dAgg_iID_aCode[ts_remove]
                        ts_remove = dTSs_iID_aCode[0]
                #---[2-2-3-2]: Base Data
                bdTS_remove_min = historyTimestamp(intervalID = iID, timestamp = aggTS, nTicks = -(nBD_keep_max-1))-1
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    dAgg_iID_target = dAgg_iID[target]
                    dTSs_iID_target = dTSs_iID[target]
                    lcas_iID_target = lcas_iID[target]
                    lTSs_iID_target = lTSs_iID[target]
                    #[3-3-3-2-1]: Last Aggregated Data
                    while dTSs_iID_target:
                        if dTSs_iID_target[0] <= bdTS_remove_min:
                            ts_remove = dTSs_iID_target.popleft()
                            del dAgg_iID_target[ts_remove]
                        else:
                            break
                    #[3-3-3-2-2]: Last Closed Aggregation
                    while lTSs_iID_target:
                        if lTSs_iID_target[0] <= bdTS_remove_min:
                            ts_remove = lTSs_iID_target.popleft()
                            del lcas_iID_target[ts_remove]
                        else:
                            break
                if bdRawTS_remove_min is None or bdTS_remove_min < bdRawTS_remove_min: bdRawTS_remove_min = bdTS_remove_min
                
            if requirements is not None and requirements['raw']:
                rawThreshold = func_gnitt(intervalID = KLINTERVAL, timestamp = aTargetTS, nTicks = -requirements['raw'])-1
                bdRawTS_remove_min = rawThreshold if bdRawTS_remove_min is None else min(bdRawTS_remove_min, rawThreshold)
            if bdRawTS_remove_min is None:
                bdRawTS_remove_min = aTargetTS-1
            #[2-3]: Memory Optimization (Raw Base Data)
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dRaw_target     = dRaw[target]
                dTSs_raw_target = dTSs_raw[target]
                ts_remove       = dTSs_raw_target[0]
                while ts_remove <= bdRawTS_remove_min:
                    dTSs_raw_target.popleft()
                    del dRaw_target[ts_remove]
                    ts_remove = dTSs_raw_target[0]

            if paperTimings is not None:
                for timestamp in tuple(paperTimings):
                    if timestamp <= bdRawTS_remove_min and timestamp < aTargetTS:
                        del paperTimings[timestamp]
            self.__expirePaperNoTrade(aTargetTS)

            #[2-4]: Analysis Result Linearization & Dispatch
            aLinearized = func_lAnalysis(dataRaw        = dRaw,
                                         dataAggregated = dAgg, 
                                         analysisPairs  = atp_sorted, 
                                         timestamp      = aTargetTS)
            if engine is not None:
                aLinearized.update(self.__combinedLinearized)
            if aLinearized['CLOSED_0']:
                parameters = {'currencyAnalysisCode': caCode,
                              'generationID': self.__generationID,
                              'linearizedAnalysis': aLinearized}
                if nnaDiagnostics:
                    parameters['nnaStatus'] = {key: dict(value) for key, value in self.__nnaObservations.items()}
                if paperSample is not None:
                    samples = paperTimings.pop(aTargetTS, {})
                    parameters['paperTiming'] = {'openTime': aTargetTS, 'generationStart_ns': paperStart_ns,
                                                  'dispatch_ns': time.perf_counter_ns(), 'samples': samples,
                                                  'sampleIntervalMinutes': 5}
                func_sendFAR(targetProcess  = 'TRADEMANAGER', 
                             functionID     = 'onAnalysisGeneration', 
                             functionParams = parameters,
                             farrHandler    = None)
                    
            #[2-5] Count Update
            count += 1
            if count == _ANALYSISCHUNKSIZE:
                break
        aTime_end_ns = time.perf_counter_ns()
        if count:
            totals = getattr(self, '_CurrencyAnalysis__diagnosticComputeTotals', None)
            if totals is not None:
                totals[0] += count
                totals[1] += aTime_end_ns-aTime_beg_ns
                if aTime_end_ns >= totals[2]:
                    self.__flushAnalysisDiagnostics(aTime_end_ns)
            aGenTime_ns = (aTime_end_ns-aTime_beg_ns)/count
        else:     aGenTime_ns = None

        #[3]: Analysis Dispatch
        if aTargetTS is not None and not getattr(self, '_CurrencyAnalysis__disposed', False):
            for (dRecv, subRequestID), lastReceived in subs.items():
                #[3-1]: Dispatch Data Formatting
                dAgg_copy = {iID: {target: dict() for target in ('kline', 'depth', 'aggTrade', 'metric')} for iID in dAgg}
                for iID in dAgg:
                    dAgg_copy_iID = dAgg_copy[iID]
                    for aCode in aParams[iID]:
                        dAgg_copy_iID[aCode] = dict()

                #[3-2]: Data Collection
                for iID in dAgg:
                    dAgg_iID      = dAgg[iID]
                    dTSs_iID      = dTSs[iID]
                    dAgg_copy_iID = dAgg_copy[iID]
                    mc_iID_adl    = mc[iID]['analysisDisplayLength']
                    adlTS         = historyTimestamp(intervalID = iID, timestamp = aTargetTS, nTicks = -(mc_iID_adl-1))
                    for target in ('kline', 'depth', 'aggTrade', 'metric') + tuple(aParams[iID]):
                        dAgg_iID_target      = dAgg_iID[target]
                        dTSs_iID_target      = dTSs_iID[target]
                        dAgg_copy_iID_target = dAgg_copy_iID[target]
                        if lastReceived is None:
                            for dTS in dTSs_iID_target:
                                data = dAgg_iID_target.get(dTS, None)
                                if dTS < adlTS or data is None:
                                    continue
                                dAgg_copy_iID_target[dTS] = data
                                if aTargetTS < dTS:
                                    break
                        else:
                            dTS = func_gnitt(intervalID = iID, timestamp = lastReceived, nTicks = 0)
                            while dTS <= aTargetTS:
                                data = dAgg_iID_target.get(dTS, None)
                                if adlTS <= dTS and data is not None:
                                    dAgg_copy_iID_target[dTS] = data
                                dTS = func_gnitt(intervalID = iID, timestamp = dTS, nTicks = 1)
                subs[(dRecv, subRequestID)] = aTargetTS

                if engine is not None:
                    dAgg_copy['combined'] = dict(self.__combinedLinearized)
                #[3-3]: Data Dispatch
                func_sendFAR(targetProcess  = self.__subscriberTargets.get((dRecv, subRequestID), 'GUI'),
                             functionID     = dRecv, 
                             functionParams = {'currencyAnalysisCode': caCode, 
                                               'subRequestID':         subRequestID,
                                               'data_agg':             dAgg_copy}, 
                             farrHandler    = None)

        #[4]: Return If Analysis Queue Is Empty
        return (not aQueue, aGenTime_ns)

    def __updateStatus(self, status):
        previousStatus = self.__status
        self.__status = status
        if status != previousStatus:
            _diagnostic('analysis_status_changes', stage = str(status))
            if _diagnosticsEnabled():
                try:
                    if status == STATUS_ERROR:
                        diagnostics.incident('analysis_failure', trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))
                    elif status == STATUS_ANALYZING:
                        diagnostics.recover('analysis_failure', trace = _trace(self.__currencySymbol, 0, self.__currencyAnalysisCode))
                except Exception:
                    pass
        if status == STATUS_ANALYZING:
            self.__paperNoTradeQuarantined = False
        if status == STATUS_ERROR:
            self.__resetSubscribers()
            self.__releaseWork()
        if self.__disposed or self.__pending:
            return
        self.announceStatus()
        if status == STATUS_QUEUED:
            self.__needQueueAppend = True

    def announceStatus(self):
        if self.__disposed or self.__pending:
            return
        self.__sendAnalysisFAR(targetProcess  = 'TRADEMANAGER',
                          functionID     = 'onCurrencyAnalysisStatusUpdate', 
                          functionParams = {'currencyAnalysisCode': self.__currencyAnalysisCode, 
                                             'generationID':         self.__generationID,
                                            'newStatus':            self.__status},
                          farrHandler    = None)
