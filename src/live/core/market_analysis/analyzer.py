#ATM Modules
from common.comm import ipc
from common.market_analysis import analyzers
import auxiliaries
import constants
from common.constants import KLINDEX_OPENTIME, KLINDEX_OPENPRICE, KLINDEX_CLOSEPRICE, KLINDEX_HIGHPRICE, KLINDEX_LOWPRICE
from live.core.market_analysis import currency_analysis

#Python Modules
import time
import termcolor
import gc
from collections import deque
from copy import deepcopy

#Constants
_IPC_THREADTYPE_MT         = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT         = ipc._THREADTYPE_AT
_IPC_PRD_INVALIDADDRESS    = ipc._PRD_INVALIDADDRESS
_IPC_FAR_INVALIDFUNCTIONID = ipc._FAR_INVALIDFUNCTIONID

_AVERAGEANALYSISGENERATIONTIME_ANNOUNCEMENTINTERVAL_NS = 1e9
_AVERAGEANALYSISGENERATIONTIME_NSAMPLES                = 1000
_AVERAGEANALYSISGENERATIONTIME_KVALUE                  = 2/(_AVERAGEANALYSISGENERATIONTIME_NSAMPLES+1)

class Analyzer:
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, ipcA, analyzerIndex):
        #IPC Assistance
        self.ipcA = ipcA

        #Analyzer ID
        self.analyzerIndex = analyzerIndex

        #Project Path
        self.path_project = path_project

        #Currency Analysis
        self.__currencyAnalysis = dict()
        self.__currencyAnalysis_currentPrep = None
        self.__currencyAnalysis_prepQueue   = deque()
        self.__marketDataSubscription       = dict()
        self.__pendingAnalysisMoves          = dict()
        self.__completedAnalysisMoveID       = 0
        self.__analysisMoves                 = dict()

        #Analyzer Status Trackers
        self.__analyzerSummary = {'averageAnalysisGenerationTime_ns':   None,
                                  'currentlyPreparingCurrencyAnalysis': self.__currencyAnalysis_currentPrep}
        self.__averageAnalysisGenerationTime_lastAnnounced_ns = 0

        #FAR Registration
        self.ipcA.addFARHandler('addCurrencyAnalysis',                        self.__far_addCurrencyAnalysis,                executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #TRADEMANAGER
        self.ipcA.addFARHandler('removeCurrencyAnalysis',                     self.__far_removeCurrencyAnalysis,             executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #TRADEMANAGER
        self.ipcA.addFARHandler('restartCurrencyAnalysis',                    self.__far_restartCurrencyAnalysis,            executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #TRADEMANAGER
        self.ipcA.addFARHandler('onKlineStreamReceival',                      self.__far_onKlineStreamReceival,              executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
        self.ipcA.addFARHandler('onDepthStreamReceival',                      self.__far_onDepthStreamReceival,              executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
        self.ipcA.addFARHandler('onAggTradeStreamReceival',                   self.__far_onAggTradeStreamReceival,           executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
        self.ipcA.addFARHandler('onMetricStreamReceival',                     self.__far_onMetricStreamReceival,             executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
        self.ipcA.addFARHandler('onCurrenciesUpdate',                         self.__far_onCurrenciesUpdate,                 executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #DATAMANAGER
        self.ipcA.addFARHandler('registerCurrencyAnalysisSubscription',   self.__far_registerCurrencyAnalysisSubscription,   executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #GUI
        self.ipcA.addFARHandler('unregisterCurrencyAnalysisSubscription', self.__far_unregisterCurrencyAnalysisSubscription, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #GUI

        self.ipcA.addFARHandler('prepareAnalysisMoves', self.__far_prepareAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('cancelAnalysisMoves', self.__far_cancelAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('commitAnalysisMoves', self.__far_commitAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('activateAnalysisMoves', self.__far_activateAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('finalizeAnalysisMoves', self.__far_finalizeAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('rollbackAnalysisMoves', self.__far_rollbackAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('recoverAnalysisMoves', self.__far_recoverAnalysisMoves, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

        #IPCA PRD Formatting
        if self.ipcA.getPRD('DATAMANAGER', 'CURRENCIES') == _IPC_PRD_INVALIDADDRESS:
            self.ipcA.formatPRD('DATAMANAGER', 'CURRENCIES', dict())

        #Process Control
        self.__processLoopContinue = True
    #Manager Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Manager Process Functions ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def start(self):
        self.ipcA.sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = 'ANALYZERSUMMARY', prdContent = self.__analyzerSummary)
        while self.__processLoopContinue:
            #Process any existing FAR and FARRs
            self.ipcA.processFARs()
            self.ipcA.processFARRs()
            #Process Currency Analysis
            self.__process()
            #Process Loop Control
            self.__loopSleeper()

    def __loopSleeper(self):
        for ca in self.__currencyAnalysis.values():
            if ca.isBusy(): return
        time.sleep(0.001)

    def terminate(self, requester):
        self.__processLoopContinue = False
    #Manager Process Functions END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Manager Internal Functions ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __process(self):
        #[1]: Instances
        aSummary  = self.__analyzerSummary
        cas       = self.__currencyAnalysis
        ca_cPrep  = self.__currencyAnalysis_currentPrep
        ca_pQueue = self.__currencyAnalysis_prepQueue
        func_sendPRDEDIT = self.ipcA.sendPRDEDIT
        func_sendFAR     = self.ipcA.sendFAR

        #[2]: Preparation Queue
        if ca_cPrep is None and ca_pQueue:
            caCode = ca_pQueue.popleft()
            self.__currencyAnalysis_currentPrep = caCode
            aSummary['currentlyPreparingCurrencyAnalysis'] = caCode
            func_sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = caCode)
            func_sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)
            
        #[3]: Currency Analysis Processing
        aGenTimes = []
        for caCode, ca in cas.items():
            preparingCA = (caCode == ca_cPrep)
            #[3-1]: Processing
            aGenTime = ca.process(allowPrep = preparingCA)
            if aGenTime is not None: aGenTimes.append(aGenTime)

            #[3-2]: Queue Append Need Check
            if ca.needQueueAppend() and caCode not in ca_pQueue:
                ca_pQueue.append(caCode)

            #[3-2]: Preparing Target Update
            if preparingCA and ca.hasPreparationFinished():
                self.__currencyAnalysis_currentPrep = None
                aSummary['currentlyPreparingCurrencyAnalysis'] = None
                func_sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = None)
                func_sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)

        #[4]: Average Analysis Generation Time Computation
        avgAGenTime_new = None
        if aGenTimes:
            avgAGenTime_new  = sum(aGenTimes)/len(aGenTimes)
            avgAGenTime_prev = aSummary['averageAnalysisGenerationTime_ns']
            if avgAGenTime_prev is not None: avgAGenTime_new = (avgAGenTime_new*_AVERAGEANALYSISGENERATIONTIME_KVALUE) + (avgAGenTime_prev*(1-_AVERAGEANALYSISGENERATIONTIME_KVALUE))
            aSummary['averageAnalysisGenerationTime_ns'] = avgAGenTime_new
            
        #[5]: Average Analysis Generation Time Announcement
        t_current_ns = time.perf_counter_ns()
        if avgAGenTime_new is not None and _AVERAGEANALYSISGENERATIONTIME_ANNOUNCEMENTINTERVAL_NS <= time.perf_counter_ns()-self.__averageAnalysisGenerationTime_lastAnnounced_ns:
            func_sendPRDEDIT(targetProcess = 'TRADEMANAGER',
                             prdAddress    = ('ANALYZERSUMMARY', 'averageAnalysisGenerationTime_ns'), 
                             prdContent    = avgAGenTime_new)
            func_sendFAR(targetProcess  = 'TRADEMANAGER',
                         functionID     = 'onAnalyzerSummaryUpdate', 
                         functionParams = {'updatedSummary': 'averageAnalysisGenerationTime_ns'}, 
                         farrHandler    = None)
            self.__averageAnalysisGenerationTime_lastAnnounced_ns = t_current_ns
    #Manager Internal Functions END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #FAR Handlers -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #<TRADEMANAGER>
    def __far_addCurrencyAnalysis(self, requester, currencyAnalysisCode, currencySymbol, currencyAnalysisConfigurationCode, currencyAnalysisConfiguration):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER': return

        #[2]: Instances
        cas          = self.__currencyAnalysis

        #[3]: Currency Analysis Generation
        if currencyAnalysisCode in cas:
            return
        ca = currency_analysis.CurrencyAnalysis(path_project                      = self.path_project,
                                               ipcA                              = self.ipcA,
                                               currencyAnalysisCode              = currencyAnalysisCode,
                                               currencySymbol                    = currencySymbol,
                                               currencyAnalysisConfigurationCode = currencyAnalysisConfigurationCode,
                                               currencyAnalysisConfiguration     = currencyAnalysisConfiguration)
        self.__activateCurrencyAnalysis(currencyAnalysisCode, ca)

    def __activateCurrencyAnalysis(self, currencyAnalysisCode, ca):
        self.__currencyAnalysis[currencyAnalysisCode] = ca
        currencySymbol = ca.getCurrencySymbol()
        func_sendFAR = self.ipcA.sendFAR

        #[1]: Market Data Subscription
        mds = self.__marketDataSubscription
        if currencySymbol in mds:
            mds[currencySymbol].add(currencyAnalysisCode)
        else:
            mds[currencySymbol] = {currencyAnalysisCode,}
            func_sendFAR(targetProcess  = 'BINANCEAPI', 
                         functionID     = 'registerStreamSubscription', 
                         functionParams = {'subscriptionID': None, 
                                           'currencySymbol': currencySymbol}, 
                         farrHandler    = None)
            func_sendFAR(targetProcess  = 'DATAMANAGER', 
                         functionID     = 'registerCurrecnyInfoSubscription', 
                         functionParams = {'symbol': currencySymbol}, 
                         farrHandler    = None)

    def __far_prepareAnalysisMoves(self, requester, requestID = None, moveID = None, analyses = None):
        #[1]: Validate the complete destination before changing live ownership.
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        pending = {}
        try:
            if type(moveID) is not int or moveID < 1 or not isinstance(analyses, list):
                raise ValueError('Invalid move preparation')
            parametersByCode = {parameters['currencyAnalysisCode']: deepcopy(parameters) for parameters in analyses}
            if len(parametersByCode) != len(analyses):
                raise ValueError('Duplicate currency analysis code')
            previous = self.__analysisMoves.get(moveID)
            if previous is not None:
                if previous['parameters'] != parametersByCode:
                    raise ValueError('Move preparation manifest changed')
                return self.__analysisMoveResponse(moveID, 'prepare', not previous['rolledBack'])
            if moveID <= self.__completedAnalysisMoveID:
                raise ValueError('Stale move preparation')
            for parameters in analyses:
                caCode = parameters['currencyAnalysisCode']
                if caCode in pending or caCode in self.__currencyAnalysis:
                    raise ValueError('Currency analysis already exists')
                ca = currency_analysis.CurrencyAnalysis(path_project = self.path_project,
                                                        ipcA = self.ipcA, pending = True,
                                                        **parameters)
                pending[caCode] = ca
                if not ca.isPreparationValid():
                    raise ValueError('Currency analysis preparation failed')
        except Exception as error:
            for ca in pending.values():
                ca.dispose()
            return self.__analysisMoveResponse(moveID, 'prepare', False, str(error))
        # The coordinator serializes moves; a newer manifest retires stale protocol state.
        for previousPending in self.__pendingAnalysisMoves.values():
            for ca in previousPending.values():
                ca.dispose()
        self.__pendingAnalysisMoves.clear()
        self.__analysisMoves.clear()
        self.__completedAnalysisMoveID = moveID
        self.__pendingAnalysisMoves[moveID] = pending
        self.__analysisMoves[moveID] = {'parameters': parametersByCode, 'activated': False,
                                       'removed': None, 'finalized': False,
                                       'rolledBack': False, 'recovered': {}}
        return self.__analysisMoveResponse(moveID, 'prepare', True)

    def __far_cancelAnalysisMoves(self, requester, moveID, refreshCodes = None):
        if requester != 'TRADEMANAGER':
            return
        for ca in self.__pendingAnalysisMoves.pop(moveID, {}).values():
            ca.dispose()
        record = self.__analysisMoves.get(moveID)
        if record is not None and not record['activated']:
            record['rolledBack'] = True
        if record is not None and refreshCodes is not None:
            for caCode in set(refreshCodes):
                ca = self.__currencyAnalysis.get(caCode)
                if ca is not None:
                    ca.announceStatus()

    def __far_commitAnalysisMoves(self, requester, requestID = None, moveID = None, removeCodes = None):
        # Compatibility path: activate destinations before removing any sources.
        record = self.__analysisMoves.get(moveID)
        if record is None:
            return self.__analysisMoveResponse(moveID, 'commit', False, 'Move was not prepared')
        result = self.__far_activateAnalysisMoves(requester, requestID, moveID, list(record['parameters']))
        if result['result']:
            result = self.__far_finalizeAnalysisMoves(requester, requestID, moveID, removeCodes)
        return self.__analysisMoveResponse(moveID, 'commit', result['result'], result.get('message', ''))

    def __far_activateAnalysisMoves(self, requester, requestID = None, moveID = None, activateCodes = None):
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        record = self.__analysisMoves.get(moveID)
        try:
            if (record is None or not isinstance(activateCodes, list)
                    or len(activateCodes) != len(set(activateCodes))
                    or set(activateCodes) != set(record['parameters'])):
                raise ValueError('Activation manifest does not match preparation')
            if record['rolledBack']:
                raise ValueError('Move was rolled back')
            if record['activated']:
                return self.__analysisMoveResponse(moveID, 'activate', True)
            pending = self.__pendingAnalysisMoves[moveID]
            for caCode, ca in pending.items():
                if caCode in self.__currencyAnalysis:
                    raise ValueError('Currency analysis already exists')
                self.__activateCurrencyAnalysis(caCode, ca)
                ca.activate()
            record['activated'] = True
            self.__pendingAnalysisMoves.pop(moveID)
        except Exception as error:
            # Include the failing object: activation may have inserted it before raising.
            if record is not None and not record['activated']:
                for caCode, ca in self.__pendingAnalysisMoves.pop(moveID, {}).items():
                    if self.__currencyAnalysis.get(caCode) is ca:
                        self.__far_removeCurrencyAnalysis(requester, caCode)
                    else:
                        ca.dispose()
                record['rolledBack'] = True
            return self.__analysisMoveResponse(moveID, 'activate', False, str(error))
        return self.__analysisMoveResponse(moveID, 'activate', True)

    def __far_finalizeAnalysisMoves(self, requester, requestID = None, moveID = None, removeCodes = None):
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        record = self.__analysisMoves.get(moveID)
        try:
            if (record is None or not isinstance(removeCodes, list)
                    or len(removeCodes) != len(set(removeCodes))
                    or set(removeCodes) & set(record['parameters']) or record['rolledBack']
                    or record['recovered'] or (record['parameters'] and not record['activated'])):
                raise ValueError('Invalid source removal manifest')
            codes = frozenset(removeCodes)
            if record['removed'] is not None and record['removed'] != codes:
                raise ValueError('Source removal manifest changed')
            if record['finalized']:
                return self.__analysisMoveResponse(moveID, 'finalize', True)
            record['removed'] = codes
            for caCode in removeCodes:
                self.__far_removeCurrencyAnalysis(requester, caCode)
            record['finalized'] = True
        except Exception as error:
            return self.__analysisMoveResponse(moveID, 'finalize', False, str(error))
        return self.__analysisMoveResponse(moveID, 'finalize', True)

    def __far_rollbackAnalysisMoves(self, requester, requestID = None, moveID = None, activateCodes = None):
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        record = self.__analysisMoves.get(moveID)
        if (record is None or not isinstance(activateCodes, list)
                or len(activateCodes) != len(set(activateCodes))
                or set(activateCodes) != set(record['parameters'])):
            return self.__analysisMoveResponse(moveID, 'rollback', False, 'Rollback manifest does not match preparation')
        if not record['rolledBack']:
            for caCode in activateCodes:
                if record['activated']:
                    self.__far_removeCurrencyAnalysis(requester, caCode)
            for ca in self.__pendingAnalysisMoves.pop(moveID, {}).values():
                ca.dispose()
            record['rolledBack'] = True
        return self.__analysisMoveResponse(moveID, 'rollback', True)

    def __far_recoverAnalysisMoves(self, requester, requestID = None, moveID = None, analyses = None):
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        record = self.__analysisMoves.get(moveID)
        created = []
        try:
            if record is None or not isinstance(analyses, list):
                raise ValueError('Move was not prepared')
            codes = [parameters['currencyAnalysisCode'] for parameters in analyses]
            if len(codes) != len(set(codes)):
                raise ValueError('Duplicate recovery code')
            allowed = set(record['parameters']) | set(record['removed'] or ()) | set(self.__currencyAnalysis)
            if not set(codes) <= allowed:
                raise ValueError('Recovery manifest contains an unknown analysis')
            for parameters in analyses:
                caCode = parameters['currencyAnalysisCode']
                if caCode in record['recovered'] and record['recovered'][caCode] != parameters:
                    raise ValueError('Recovery manifest changed')
                if caCode not in self.__currencyAnalysis:
                    ca = currency_analysis.CurrencyAnalysis(path_project = self.path_project,
                                                           ipcA = self.ipcA, pending = True, **parameters)
                    if not ca.isPreparationValid():
                        ca.dispose()
                        raise ValueError('Recovery preparation failed')
                    created.append((caCode, ca))
                    self.__activateCurrencyAnalysis(caCode, ca)
                    ca.activate()
                record['recovered'][caCode] = deepcopy(parameters)
        except Exception as error:
            for caCode, ca in created:
                if self.__currencyAnalysis.get(caCode) is ca:
                    self.__far_removeCurrencyAnalysis(requester, caCode)
                else:
                    ca.dispose()
            return self.__analysisMoveResponse(moveID, 'recover', False, str(error))
        return self.__analysisMoveResponse(moveID, 'recover', True)

    def __analysisMoveResponse(self, moveID, phase, result, message = ''):
        self.ipcA.sendFAR(targetProcess = 'TRADEMANAGER',
                         functionID = 'onAnalysisMovesResponse',
                         functionParams = {'moveID': moveID, 'phase': phase,
                                           'result': result, 'message': message},
                         farrHandler = None)
        return {'result': result, 'message': message}

    def __far_restartCurrencyAnalysis(self, requester, currencyAnalysisCode, currencyAnalysisConfiguration):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER': return
        
        #[2]: Currency Analysis Check
        ca = self.__currencyAnalysis.get(currencyAnalysisCode, None)
        if ca is None: return

        #[3]: Restart
        ca.restart(currencyAnalysisConfiguration = currencyAnalysisConfiguration)
        if self.__currencyAnalysis_currentPrep == currencyAnalysisCode:
            self.__currencyAnalysis_currentPrep = None
            self.__analyzerSummary['currentlyPreparingCurrencyAnalysis'] = None
            self.ipcA.sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = None)
            self.ipcA.sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)
        while currencyAnalysisCode in self.__currencyAnalysis_prepQueue:
            self.__currencyAnalysis_prepQueue.remove(currencyAnalysisCode)

    def __far_removeCurrencyAnalysis(self, requester, currencyAnalysisCode):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER': return

        #[2]: Instances
        cas          = self.__currencyAnalysis
        ca_cp        = self.__currencyAnalysis_currentPrep
        ca_pq        = self.__currencyAnalysis_prepQueue
        func_sendPRDEDIT = self.ipcA.sendPRDEDIT
        func_sendFAR     = self.ipcA.sendFAR

        #[3]: Currency Analysis Existence Check
        ca = cas.get(currencyAnalysisCode, None)
        if ca is None: return
        cSymbol = ca.getCurrencySymbol()

        #[4]: Market Data Subscription
        mds = self.__marketDataSubscription
        mds[cSymbol].remove(currencyAnalysisCode)
        if not mds[cSymbol]:
            del mds[cSymbol]
            func_sendFAR(targetProcess  = 'BINANCEAPI', 
                         functionID     = 'unregisterStreamSubscription', 
                         functionParams = {'subscriptionID': None, 'currencySymbol': cSymbol}, 
                         farrHandler    = None)
            func_sendFAR(targetProcess  = 'DATAMANAGER', 
                         functionID     = 'unregisterCurrecnyInfoSubscription', 
                         functionParams = {'symbol': cSymbol}, 
                         farrHandler    = None)

        #[5]: Currency Analysis
        ca.dispose()
        del cas[currencyAnalysisCode]
        if ca_cp == currencyAnalysisCode:
            self.__currencyAnalysis_currentPrep                          = None
            self.__analyzerSummary['currentlyPreparingCurrencyAnalysis'] = None
            func_sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = None)
            func_sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)
        while currencyAnalysisCode in ca_pq:
            ca_pq.remove(currencyAnalysisCode)


    #<BINANCEAPI>
    def __far_onKlineStreamReceival(self, requester, symbol, kline):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return

        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            cas[caCode].onDataStreamReceival(target = 'kline', stream = kline)

    def __far_onDepthStreamReceival(self, requester, symbol, depth):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return
        
        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            cas[caCode].onDataStreamReceival(target = 'depth', stream = depth)

    def __far_onAggTradeStreamReceival(self, requester, symbol, aggTrade):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return

        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            cas[caCode].onDataStreamReceival(target = 'aggTrade', stream = aggTrade)

    def __far_onMetricStreamReceival(self, requester, symbol, metric):
            #[1]: Source Check
            if requester != 'BINANCEAPI':
                return
    
            #[2]: Instances
            cas = self.__currencyAnalysis
            mds = self.__marketDataSubscription
    
            #[3]: Subscription Check
            if symbol not in mds:
                return
    
            #[4]: Data Rerouting
            for caCode in mds[symbol]:
                cas[caCode].onDataStreamReceival(target = 'metric', stream = metric)

    #<DATAMANAGER>
    def __far_onCurrenciesUpdate(self, requester, updatedContents):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            pass

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Update Read
        for uContent in updatedContents:
            symbol = uContent['symbol']
            if symbol not in mds:
                continue
            #[3-1]: Currency Analysis Response
            cInfo = self.ipcA.getPRD(processName = 'DATAMANAGER', prdAddress = ('CURRENCIES', symbol))
            for caCode in mds[symbol]:
                cas[caCode].onCurrencyUpdate(currencyInfo = cInfo)

            #[3-2]: Local Read
            contentID      = uContent['id']
            contentID_type = type(contentID)
            if contentID_type == str:
                if contentID == '_ONFIRSTSUBSCRIPTION':
                    pass
            elif contentID_type == tuple: 
                pass
    
    #<GUI>
    def __far_registerCurrencyAnalysisSubscription(self, requester, requestID, currencyAnalysisCode, dataReceiver):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return None
        
        #[2]: Currency Analysis
        ca = self.__currencyAnalysis.get(currencyAnalysisCode, None)
        if ca is None:
            return None
        return ca.addSubscriber(subscriber = dataReceiver, requestID = requestID, targetProcess = requester)
        
    def __far_unregisterCurrencyAnalysisSubscription(self, requester, currencyAnalysisCode, dataReceiver, subRequestID):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return
        
        #[2]: Currency Analysis Update
        ca = self.__currencyAnalysis.get(currencyAnalysisCode, None)
        if ca is None:
            return
        ca.removeSubscriber(subscriber = dataReceiver, subRequestID = subRequestID)
    #FAR Handlers END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
