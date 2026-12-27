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
    def __init__(self, path_project, ipcA, analyzerIndex, inferenceEndpoint = None):
        #IPC Assistance
        self.ipcA = ipcA

        #Analyzer ID
        self.analyzerIndex = analyzerIndex

        #Project Path
        self.path_project = path_project
        self.__inferenceEndpoint = inferenceEndpoint
        self.__inferenceClient = None

        #Currency Analysis
        self.__currencyAnalysis = dict()
        self.__analysisGenerations = dict()
        self.__retiredAnalysisGeneration = 0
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
        self.ipcA.addFARHandler('getCurrencyAnalysisGeneration',             self.__far_getCurrencyAnalysisGeneration,      executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #TRADEMANAGER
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
        try:
            while self.__processLoopContinue:
                #Process any existing FAR and FARRs
                self.ipcA.processFARs()
                self.ipcA.processFARRs()
                #Process Currency Analysis
                self.__process()
                #Process Loop Control
                self.__loopSleeper()
        finally:
            for ca in tuple(self.__currencyAnalysis.values()):
                ca.dispose()
            for analyses in self.__pendingAnalysisMoves.values():
                for ca in analyses.values():
                    ca.dispose()
            if self.__inferenceClient is not None:
                self.__inferenceClient.close()

    def __loopSleeper(self):
        for ca in self.__currencyAnalysis.values():
            if ca.isBusy(): return
        time.sleep(0.001)

    def terminate(self, requester):
        self.__processLoopContinue = False

    def __getInferenceClient(self, configuration):
        if not isinstance(configuration, dict) or configuration.get('nnaExecutionMode', 'LOCAL') != 'DEDICATED':
            return None
        if self.__inferenceClient is None and self.__inferenceEndpoint is not None:
            from common.neural_networks.inference_service import InferenceClient
            self.__inferenceClient = InferenceClient(self.__inferenceEndpoint)
        return self.__inferenceClient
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
    def __far_addCurrencyAnalysis(self, requester, requestID = None, currencyAnalysisCode = None, currencySymbol = None, currencyAnalysisConfigurationCode = None, currencyAnalysisConfiguration = None, generationID = None):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER':
            return self.__analysisResponse(False, generationID, 'Invalid requester')

        #[2]: Instances
        cas          = self.__currencyAnalysis

        #[3]: Currency Analysis Generation
        ca = None
        try:
            if not isinstance(currencyAnalysisCode, str) or not currencyAnalysisCode or not isinstance(currencySymbol, str) or not currencySymbol:
                raise ValueError('Invalid currency analysis identity')
            if type(generationID) is not int or generationID <= max(self.__retiredAnalysisGeneration, self.__analysisGenerations.get(currencyAnalysisCode, 0)):
                raise ValueError('Invalid or stale analysis generation')
            if currencyAnalysisCode in cas:
                raise ValueError('Currency analysis already exists')
            ca = currency_analysis.CurrencyAnalysis(inferenceClient                   = self.__getInferenceClient(currencyAnalysisConfiguration),
                                                   path_project                      = self.path_project,
                                                   ipcA                              = self.ipcA,
                                                   currencyAnalysisCode              = currencyAnalysisCode,
                                                   currencySymbol                    = currencySymbol,
                                                   currencyAnalysisConfigurationCode = currencyAnalysisConfigurationCode,
                                                   currencyAnalysisConfiguration     = currencyAnalysisConfiguration,
                                                   generationID                      = generationID,
                                                   pending                           = True)
            if not ca.isPreparationValid():
                raise ValueError('Currency analysis preparation failed')
            self.__activateCurrencyAnalysis(currencyAnalysisCode, ca)
            ca.activate(refresh = False, announce = False)
        except Exception as error:
            try:
                if ca is not None:
                    if cas.get(currencyAnalysisCode) is ca:
                        cleanup = self.__far_removeCurrencyAnalysis(requester, currencyAnalysisCode = currencyAnalysisCode, generationID = generationID)
                        if cleanup['result'] is not True:
                            return self.__analysisResponse(False, generationID, str(error) + '; cleanup failed: ' + cleanup['message'], currencyAnalysisCode)
                    else:
                        ca.dispose()
            except Exception as cleanupError:
                return self.__analysisResponse(False, generationID, str(error) + '; cleanup failed: ' + str(cleanupError), currencyAnalysisCode)
            return self.__analysisResponse(False, generationID, str(error), currencyAnalysisCode)
        return self.__analysisResponse(True, generationID, 'Currency analysis created', currencyAnalysisCode)

    def __analysisResponse(self, result, generationID, message, currencyAnalysisCode = None):
        currency_analysis._diagnostic('analysis_control_responses', reason = 'success' if result else 'failed')
        ca = self.__currencyAnalysis.get(currencyAnalysisCode) if isinstance(currencyAnalysisCode, str) else None
        return {'result': result, 'generationID': generationID, 'message': message,
                'exists': ca is not None, 'currentGenerationID': None if ca is None else ca.getGenerationID(),
                'disposed': False if ca is None else ca.isDisposed()}

    def __far_getCurrencyAnalysisGeneration(self, requester, requestID = None, currencyAnalysisCode = None):
        if requester != 'TRADEMANAGER' or not isinstance(currencyAnalysisCode, str) or not currencyAnalysisCode:
            return {'result': False, 'currencyAnalysisCode': currencyAnalysisCode,
                    'generationID': None, 'exists': False, 'message': 'Invalid generation query'}
        ca = self.__currencyAnalysis.get(currencyAnalysisCode)
        return {'result': True, 'currencyAnalysisCode': currencyAnalysisCode,
                'generationID': None if ca is None else ca.getGenerationID(),
                'exists': ca is not None, 'message': 'Currency analysis generation read'}

    def __activateCurrencyAnalysis(self, currencyAnalysisCode, ca):
        currency_analysis._diagnostic('analysis_activations', stage = 'analyzer')
        self.__currencyAnalysis[currencyAnalysisCode] = ca
        self.__analysisGenerations[currencyAnalysisCode] = ca.getGenerationID()
        currencySymbol = ca.getCurrencySymbol()
        func_sendFAR = self.ipcA.sendFAR

        #[1]: Market Data Subscription
        mds = self.__marketDataSubscription
        if currencySymbol in mds:
            mds[currencySymbol].add(currencyAnalysisCode)
            if currencyAnalysisCode.startswith('PAPER_'):
                func_sendFAR(targetProcess = 'BINANCEAPI', functionID = 'registerStreamSubscription',
                             functionParams = {'subscriptionID': None, 'currencySymbol': currencySymbol,
                                               'paperTiming': True, 'earlyAggTradeClose': True}, farrHandler = None)
        else:
            mds[currencySymbol] = {currencyAnalysisCode,}
            streamParameters = {'subscriptionID': None, 'currencySymbol': currencySymbol}
            if currencyAnalysisCode.startswith('PAPER_'):
                streamParameters['paperTiming'] = True
                streamParameters['earlyAggTradeClose'] = True
            func_sendFAR(targetProcess  = 'BINANCEAPI', 
                         functionID     = 'registerStreamSubscription', 
                         functionParams = streamParameters,
                         farrHandler    = None)
            func_sendFAR(targetProcess  = 'DATAMANAGER', 
                         functionID     = 'registerCurrecnyInfoSubscription', 
                         functionParams = {'symbol': currencySymbol}, 
                         farrHandler    = None)

    def __far_prepareAnalysisMoves(self, requester, requestID = None, moveID = None, analyses = None, generations = None):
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
            expected = {code: parameters.get('generationID') for code, parameters in parametersByCode.items()}
            if generations is not None and generations != expected:
                raise ValueError('Preparation generations do not match manifest')
            previous = self.__analysisMoves.get(moveID)
            if previous is not None:
                if previous['parameters'] != parametersByCode:
                    raise ValueError('Move preparation manifest changed')
                return self.__analysisMoveResponse(moveID, 'prepare', not previous['rolledBack'])
            if moveID <= self.__completedAnalysisMoveID:
                raise ValueError('Stale move preparation')
            for parameters in analyses:
                caCode = parameters['currencyAnalysisCode']
                generationID = parameters.get('generationID')
                if type(generationID) is not int or generationID <= max(self.__retiredAnalysisGeneration, self.__analysisGenerations.get(caCode, 0)):
                    raise ValueError('Invalid or stale analysis generation')
                if caCode in pending or caCode in self.__currencyAnalysis:
                    raise ValueError('Currency analysis already exists')
                ca = currency_analysis.CurrencyAnalysis(inferenceClient = self.__getInferenceClient(parameters.get('currencyAnalysisConfiguration')),
                                                        path_project = self.path_project,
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
                                       'rolledBack': False, 'recovered': {}, 'recoveredGenerations': {},
                                       'sourceGenerations': {code: ca.getGenerationID() for code, ca in self.__currencyAnalysis.items()}}
        return self.__analysisMoveResponse(moveID, 'prepare', True)

    def __far_cancelAnalysisMoves(self, requester, moveID, refreshCodes = None, generations = None):
        if requester != 'TRADEMANAGER':
            return
        for ca in self.__pendingAnalysisMoves.pop(moveID, {}).values():
            ca.dispose()
        record = self.__analysisMoves.get(moveID)
        if record is not None and not record['activated']:
            record['rolledBack'] = True
        if (record is not None or generations is not None) and refreshCodes is not None:
            for caCode in set(refreshCodes):
                ca = self.__currencyAnalysis.get(caCode)
                expected = (generations or {}).get(caCode)
                if expected is None and record is not None:
                    expected = record['recoveredGenerations'].get(caCode, record['parameters'].get(caCode, {}).get('generationID', record['sourceGenerations'].get(caCode)))
                if ca is not None and ca.getGenerationID() == expected:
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

    def __far_activateAnalysisMoves(self, requester, requestID = None, moveID = None, activateCodes = None, generations = None):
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
            expected = {code: parameters['generationID'] for code, parameters in record['parameters'].items()}
            if generations is not None and generations != expected:
                raise ValueError('Activation generations do not match preparation')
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
                        self.__removeCurrencyAnalysis(caCode)
                    else:
                        ca.dispose()
                record['rolledBack'] = True
            return self.__analysisMoveResponse(moveID, 'activate', False, str(error))
        return self.__analysisMoveResponse(moveID, 'activate', True)

    def __far_finalizeAnalysisMoves(self, requester, requestID = None, moveID = None, removeCodes = None, generations = None):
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
            expected = {code: record['sourceGenerations'].get(code) for code in removeCodes}
            if any(type(generation) is not int or generation < 1 for generation in expected.values()):
                raise ValueError('Source analysis does not exist')
            if generations is not None and generations != expected:
                raise ValueError('Source generations do not match preparation')
            if record['removed'] is not None and record['removed'] != codes:
                raise ValueError('Source removal manifest changed')
            if record['finalized']:
                return self.__analysisMoveResponse(moveID, 'finalize', True)
            for caCode, generationID in expected.items():
                ca = self.__currencyAnalysis.get(caCode)
                if ca is None or ca.getGenerationID() != generationID:
                    raise ValueError('Source analysis generation does not match')
            record['removed'] = codes
            for caCode in removeCodes:
                self.__removeCurrencyAnalysis(caCode)
            record['finalized'] = True
        except Exception as error:
            return self.__analysisMoveResponse(moveID, 'finalize', False, str(error))
        return self.__analysisMoveResponse(moveID, 'finalize', True)

    def __far_rollbackAnalysisMoves(self, requester, requestID = None, moveID = None, activateCodes = None, generations = None):
        if requester != 'TRADEMANAGER':
            return {'result': False, 'message': 'Invalid requester'}
        record = self.__analysisMoves.get(moveID)
        if (record is None or not isinstance(activateCodes, list)
                or len(activateCodes) != len(set(activateCodes))
                or set(activateCodes) != set(record['parameters'])):
            return self.__analysisMoveResponse(moveID, 'rollback', False, 'Rollback manifest does not match preparation')
        expected = {code: parameters['generationID'] for code, parameters in record['parameters'].items()}
        if generations is not None and generations != expected:
            return self.__analysisMoveResponse(moveID, 'rollback', False, 'Rollback generations do not match preparation')
        if not record['rolledBack']:
            for caCode in activateCodes:
                if record['activated']:
                    ca = self.__currencyAnalysis.get(caCode)
                    if ca is None or ca.getGenerationID() != expected[caCode]:
                        return self.__analysisMoveResponse(moveID, 'rollback', False, 'Destination analysis generation does not match')
            for caCode in activateCodes:
                if record['activated']:
                    self.__removeCurrencyAnalysis(caCode)
            for ca in self.__pendingAnalysisMoves.pop(moveID, {}).values():
                ca.dispose()
            record['rolledBack'] = True
        return self.__analysisMoveResponse(moveID, 'rollback', True)

    def __far_recoverAnalysisMoves(self, requester, requestID = None, moveID = None, analyses = None, generations = None):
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
            expected = {parameters['currencyAnalysisCode']: parameters.get('generationID') for parameters in analyses}
            if generations is not None and generations != expected:
                raise ValueError('Recovery generations do not match manifest')
            allowed = set(record['parameters']) | set(record['removed'] or ()) | set(self.__currencyAnalysis)
            if not set(codes) <= allowed:
                raise ValueError('Recovery manifest contains an unknown analysis')
            for parameters in analyses:
                caCode = parameters['currencyAnalysisCode']
                generationID = parameters.get('generationID')
                existingGenerationID = parameters.get('existingGenerationID')
                if type(generationID) is not int or generationID < 1:
                    raise ValueError('Invalid recovery generation')
                if existingGenerationID is not None and (type(existingGenerationID) is not int or existingGenerationID < 1):
                    raise ValueError('Invalid existing recovery generation')
                if caCode in record['recovered'] and record['recovered'][caCode] != parameters:
                    raise ValueError('Recovery manifest changed')
                existing = self.__currencyAnalysis.get(caCode)
                if existing is not None:
                    actual = existing.getGenerationID()
                    if actual not in (generationID, existingGenerationID):
                        raise ValueError('Recovery analysis generation does not match')
                else:
                    if generationID <= max(self.__retiredAnalysisGeneration, self.__analysisGenerations.get(caCode, 0)):
                        raise ValueError('Stale recovery generation')
                    constructorParameters = {key: value for key, value in parameters.items() if key != 'existingGenerationID'}
                    ca = currency_analysis.CurrencyAnalysis(inferenceClient = self.__getInferenceClient(constructorParameters.get('currencyAnalysisConfiguration')),
                                                           path_project = self.path_project,
                                                           ipcA = self.ipcA, pending = True, **constructorParameters)
                    if not ca.isPreparationValid():
                        ca.dispose()
                        raise ValueError('Recovery preparation failed')
                    created.append((caCode, ca))
                    self.__activateCurrencyAnalysis(caCode, ca)
                    ca.activate()
                    actual = generationID
                record['recovered'][caCode] = deepcopy(parameters)
                record['recoveredGenerations'][caCode] = actual
        except Exception as error:
            for caCode, ca in created:
                if self.__currencyAnalysis.get(caCode) is ca:
                    self.__removeCurrencyAnalysis(caCode)
                else:
                    ca.dispose()
            return self.__analysisMoveResponse(moveID, 'recover', False, str(error))
        return self.__analysisMoveResponse(moveID, 'recover', True)

    def __analysisMoveResponse(self, moveID, phase, result, message = ''):
        currency_analysis._diagnostic('analysis_moves', stage = phase, reason = 'success' if result else 'failed')
        record = self.__analysisMoves.get(moveID)
        generations = {}
        if record is not None:
            if phase == 'recover':
                generations = record['recoveredGenerations'].copy()
            elif phase == 'finalize':
                generations = {code: record['sourceGenerations'][code] for code in record['removed'] or ()}
            else:
                generations = {code: parameters['generationID'] for code, parameters in record['parameters'].items()}
        self.ipcA.sendFAR(targetProcess = 'TRADEMANAGER',
                         functionID = 'onAnalysisMovesResponse',
                         functionParams = {'moveID': moveID, 'phase': phase,
                                           'result': result, 'message': message, 'generations': generations},
                         farrHandler = None)
        return {'result': result, 'message': message, 'generations': generations}

    def __far_restartCurrencyAnalysis(self, requester, requestID = None, currencyAnalysisCode = None, currencyAnalysisConfiguration = None, generationID = None, expectedGenerationID = None):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER':
            return self.__analysisResponse(False, generationID, 'Invalid requester')
        
        #[2]: Currency Analysis Check
        if not isinstance(currencyAnalysisCode, str) or not currencyAnalysisCode:
            return self.__analysisResponse(False, generationID, 'Invalid currency analysis code', currencyAnalysisCode)
        ca = self.__currencyAnalysis.get(currencyAnalysisCode, None)
        if ca is None:
            return self.__analysisResponse(False, generationID, 'Currency analysis does not exist', currencyAnalysisCode)
        if type(expectedGenerationID) is not int or ca.getGenerationID() != expectedGenerationID:
            return self.__analysisResponse(False, generationID, 'Analysis generation does not match', currencyAnalysisCode)
        if type(generationID) is not int or generationID <= max(self.__retiredAnalysisGeneration, self.__analysisGenerations.get(currencyAnalysisCode, 0)):
            return self.__analysisResponse(False, generationID, 'Invalid or stale analysis generation', currencyAnalysisCode)

        #[3]: Restart
        replacement = None
        try:
            replacement = currency_analysis.CurrencyAnalysis(inferenceClient = self.__getInferenceClient(currencyAnalysisConfiguration),
                                                            path_project = self.path_project,
                                                            ipcA = self.ipcA,
                                                            currencyAnalysisCode = currencyAnalysisCode,
                                                            currencySymbol = ca.getCurrencySymbol(),
                                                            currencyAnalysisConfigurationCode = ca.getConfigurationCode(),
                                                            currencyAnalysisConfiguration = currencyAnalysisConfiguration,
                                                            generationID = generationID,
                                                            pending = True)
            if not replacement.isPreparationValid():
                raise ValueError('Currency analysis preparation failed')
            replacement.activate(refresh = False)
            ca.dispose()
        except Exception as error:
            if replacement is not None:
                try:
                    replacement.dispose()
                except Exception as cleanupError:
                    return self.__analysisResponse(False, generationID, str(error) + '; cleanup failed: ' + str(cleanupError), currencyAnalysisCode)
            return self.__analysisResponse(False, generationID, str(error), currencyAnalysisCode)
        self.__currencyAnalysis[currencyAnalysisCode] = replacement
        self.__analysisGenerations[currencyAnalysisCode] = generationID
        if self.__currencyAnalysis_currentPrep == currencyAnalysisCode:
            self.__currencyAnalysis_currentPrep = None
            self.__analyzerSummary['currentlyPreparingCurrencyAnalysis'] = None
            self.ipcA.sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = None)
            self.ipcA.sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)
        while currencyAnalysisCode in self.__currencyAnalysis_prepQueue:
            self.__currencyAnalysis_prepQueue.remove(currencyAnalysisCode)
        currency_analysis._diagnostic('analysis_restarts', stage = 'analyzer')
        return self.__analysisResponse(True, generationID, 'Currency analysis restarted', currencyAnalysisCode)

    def __far_removeCurrencyAnalysis(self, requester, requestID = None, currencyAnalysisCode = None, generationID = None):
        #[1]: Requester Check
        if requester != 'TRADEMANAGER':
            return self.__analysisResponse(False, generationID, 'Invalid requester')

        if not isinstance(currencyAnalysisCode, str) or not currencyAnalysisCode:
            return self.__analysisResponse(False, generationID, 'Invalid currency analysis code', currencyAnalysisCode)
        ca = self.__currencyAnalysis.get(currencyAnalysisCode)
        if ca is None:
            return self.__analysisResponse(False, generationID, 'Currency analysis does not exist', currencyAnalysisCode)
        if type(generationID) is not int or generationID < 1 or ca.getGenerationID() != generationID:
            return self.__analysisResponse(False, generationID, 'Analysis generation does not match', currencyAnalysisCode)
        try:
            self.__removeCurrencyAnalysis(currencyAnalysisCode)
        except Exception as error:
            return self.__analysisResponse(False, generationID, str(error), currencyAnalysisCode)
        return self.__analysisResponse(True, generationID, 'Currency analysis removed', currencyAnalysisCode)

    def __removeCurrencyAnalysis(self, currencyAnalysisCode):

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
        self.__retiredAnalysisGeneration = max(self.__retiredAnalysisGeneration, ca.getGenerationID())
        self.__analysisGenerations.pop(currencyAnalysisCode, None)
        if ca_cp == currencyAnalysisCode:
            self.__currencyAnalysis_currentPrep                          = None
            self.__analyzerSummary['currentlyPreparingCurrencyAnalysis'] = None
            func_sendPRDEDIT(targetProcess = 'TRADEMANAGER', prdAddress = ('ANALYZERSUMMARY', 'currentlyPreparingCurrencyAnalysis'), prdContent = None)
            func_sendFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalyzerSummaryUpdate', functionParams = {'updatedSummary': 'currentlyPreparingCurrencyAnalysis'}, farrHandler = None)
        while currencyAnalysisCode in ca_pq:
            ca_pq.remove(currencyAnalysisCode)


    #<BINANCEAPI>
    def __far_onKlineStreamReceival(self, requester, symbol, kline, apiSent_ns = None):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return

        received_ns = time.perf_counter_ns() if apiSent_ns is not None else None
        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            if apiSent_ns is not None and (caCode.startswith('PAPER_') or currency_analysis._diagnosticsEnabled()):
                cas[caCode].onDataStreamReceival(target = 'kline', stream = kline,
                                                apiSent_ns = apiSent_ns, analyzerReceived_ns = received_ns)
            else:
                cas[caCode].onDataStreamReceival(target = 'kline', stream = kline)

    def __far_onDepthStreamReceival(self, requester, symbol, depth, apiSent_ns = None):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return
        
        received_ns = time.perf_counter_ns() if apiSent_ns is not None else None
        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            if apiSent_ns is not None and (caCode.startswith('PAPER_') or currency_analysis._diagnosticsEnabled()):
                cas[caCode].onDataStreamReceival(target = 'depth', stream = depth,
                                                apiSent_ns = apiSent_ns, analyzerReceived_ns = received_ns)
            else:
                cas[caCode].onDataStreamReceival(target = 'depth', stream = depth)

    def __far_onAggTradeStreamReceival(self, requester, symbol, aggTrade, apiSent_ns = None, paperEarlyClose = False, confirmedNoTrade = False):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        if confirmedNoTrade and not paperEarlyClose:
            return

        #[2]: Instances
        cas = self.__currencyAnalysis
        mds = self.__marketDataSubscription

        #[3]: Subscription Check
        if symbol not in mds:
            return

        received_ns = time.perf_counter_ns() if apiSent_ns is not None else None
        #[4]: Data Rerouting
        for caCode in mds[symbol]:
            if paperEarlyClose:
                cas[caCode].onDataStreamReceival(target = 'aggTrade', stream = aggTrade,
                                                apiSent_ns = apiSent_ns, analyzerReceived_ns = received_ns,
                                                paperEarlyClose = True, confirmedNoTrade = confirmedNoTrade)
                continue
            if apiSent_ns is not None and (caCode.startswith('PAPER_') or currency_analysis._diagnosticsEnabled()):
                cas[caCode].onDataStreamReceival(target = 'aggTrade', stream = aggTrade,
                                                apiSent_ns = apiSent_ns, analyzerReceived_ns = received_ns)
            else:
                cas[caCode].onDataStreamReceival(target = 'aggTrade', stream = aggTrade)

    def __far_onMetricStreamReceival(self, requester, symbol, metric, apiSent_ns = None):
            #[1]: Source Check
            if requester != 'BINANCEAPI':
                return
    
            #[2]: Instances
            cas = self.__currencyAnalysis
            mds = self.__marketDataSubscription
    
            #[3]: Subscription Check
            if symbol not in mds:
                return
    
            received_ns = time.perf_counter_ns() if apiSent_ns is not None else None
            #[4]: Data Rerouting
            for caCode in mds[symbol]:
                if apiSent_ns is not None and (caCode.startswith('PAPER_') or currency_analysis._diagnosticsEnabled()):
                    cas[caCode].onDataStreamReceival(target = 'metric', stream = metric,
                                                    apiSent_ns = apiSent_ns, analyzerReceived_ns = received_ns)
                else:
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
