#ATM Modules
from common.comm import ipc
from common.logs.logger import getLogger
from common.trade_strat.strategy_loader import DEFAULT_ANALYSIS_HISTORY_SIZE
import auxiliaries
from live.core import paper_timing
import constants
import live.core.market_analysis.currency_analysis as caWorker
from live.core.market_analysis.currency_analysis_record import CurrencyAnalysisRecord, CurrencyAnalysisStatus
from live.core.market_analysis.analyzer_allocator import AnalyzerAllocator

#Python Modules
import time
import termcolor
import json
import traceback
from pathlib import Path
from datetime import datetime
from collections import deque
from itertools import islice

_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
KLINTERVAL = constants.KLINTERVAL
KLINTERVAL_S = constants.KLINTERVAL_S
_ANALYSIS_COMMAND_TIMEOUT_S = 15
_LOGGER = getLogger(__name__)
_CURRENCYANALYSIS_STATUSINTERPRETATIONS = {
    caWorker.STATUS_WAITINGSTREAM: CurrencyAnalysisStatus.WAITINGSTREAM,
    caWorker.STATUS_WAITINGDATAAVAILABLE: CurrencyAnalysisStatus.WAITINGDATAAVAILABLE,
    caWorker.STATUS_QUEUED: CurrencyAnalysisStatus.QUEUED,
    caWorker.STATUS_FETCHING: CurrencyAnalysisStatus.FETCHING,
    caWorker.STATUS_INITIALANALYZING: CurrencyAnalysisStatus.INITIALANALYZING,
    caWorker.STATUS_ANALYZING: CurrencyAnalysisStatus.ANALYZING,
    caWorker.STATUS_ERROR: CurrencyAnalysisStatus.ERROR}


class CurrencyAnalyses:
    from common import diagnostics as __diagnostics
    __diagnosticTimingNames = ('analysis_tm_received', 'analyzer_to_tm_ms', 'analysis_generation_ms',
        'kline_api_to_analyzer_ms', 'kline_stream_to_tm_ms', 'depth_api_to_analyzer_ms', 'depth_stream_to_tm_ms',
        'aggtrade_api_to_analyzer_ms', 'aggtrade_stream_to_tm_ms', 'metric_api_to_analyzer_ms', 'metric_stream_to_tm_ms')
    #Initialization -----------------------------------------------------------------------
    def __init__(self, path_project, ipcA, tmConfig, analyzerProcessNames, currencies, currencyAnalysisConfigurations):
        self.__path_cal = Path(path_project)/'sys'/'data'/'live'/'core'/'tm'/'cal.json'
        self.__ipcA = ipcA
        self.__tmConfig = tmConfig
        self.__currencies = currencies
        self.__caConfigs = currencyAnalysisConfigurations
        self.__currencyAnalyses = dict()
        self.__currencyAnalyses_bySymbol = dict()
        self.__linearizedAnalyses = dict()
        self.__updates = deque()
        self.__deferredPlacementUpdates = deque()
        self.__generationSequence = 0
        self.__commands = dict()
        self.__uncertainAnalyses = set()
        self.__allocator = AnalyzerAllocator(
            ipcA, analyzerProcessNames, self.__currencyAnalyses, self.__resetAnalysis,
            self.__announceAnalysisOwner, self.__placementFinished, self.__logger,
            hasPendingLifecycle = lambda: bool(self.__commands) or bool(self.__uncertainAnalyses),
            nextGeneration = self.__nextGeneration)
        ipcA.addFARHandler('addCurrencyAnalysis', self.__far_addCurrencyAnalysis, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        ipcA.addFARHandler('removeCurrencyAnalysis', self.__far_removeCurrencyAnalysis, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        ipcA.addFARHandler('restartCurrencyAnalysis', self.__far_restartCurrencyAnalysis, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        ipcA.addFARHandler('onAnalyzerSummaryUpdate', self.__far_onAnalyzerSummaryUpdate, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        ipcA.addFARHandler('onCurrencyAnalysisStatusUpdate', self.__far_onCurrencyAnalysisStatusUpdate, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        ipcA.addFARHandler('onAnalysisGeneration', self.__far_onAnalysisGeneration, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        ipcA.addFARHandler('onAnalysisMovesResponse', self.__far_onAnalysisMovesResponse, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.__readCurrencyAnalysisList()
        ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CURRENCYANALYSIS',
                        prdContent = {code: ca.descriptor() for code, ca in self.__currencyAnalyses.items()})

    #IPC Handlers -------------------------------------------------------------------------
    def __validRequester(self, requester):
        return requester == 'MAIN' or self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',))

    def __respond(self, requester, requestID, result):
        if requestID is not None:
            self.__ipcA.sendFARR(targetProcess = requester, functionResult = result, requestID = requestID)
        return result

    def __far_addCurrencyAnalysis(self, requester, requestID, currencySymbol, currencyAnalysisCode, currencyAnalysisConfigurationCode):
        if not self.__validRequester(requester):
            return self.__respond(requester, requestID, self.__response('add', currencyAnalysisCode, False, 'INVALID REQUESTER'))
        return self.__addCurrencyAnalysis(currencyAnalysisCode, currencySymbol, currencyAnalysisConfigurationCode,
                                          False, requester, requestID)

    def __far_restartCurrencyAnalysis(self, requester, requestID, currencyAnalysisCode):
        if not self.__validRequester(requester):
            return self.__respond(requester, requestID, self.__response('restart', currencyAnalysisCode, False, 'INVALID REQUESTER'))
        return self.__restartCurrencyAnalysis(currencyAnalysisCode, requester, requestID)

    def __far_removeCurrencyAnalysis(self, requester, requestID, currencyAnalysisCode):
        if not self.__validRequester(requester):
            return self.__respond(requester, requestID, self.__response('remove', currencyAnalysisCode, False, 'INVALID REQUESTER'))
        return self.__removeCurrencyAnalysis(currencyAnalysisCode, requester, requestID)

    def __far_onAnalyzerSummaryUpdate(self, requester, updatedSummary):
        if requester not in {a['processName'] for a in self.__allocator.analyzers}:
            return
        if updatedSummary != 'averageAnalysisGenerationTime_ns':
            return
        aIdx = int(requester[8:])
        aagt_ns = self.__ipcA.getPRD(processName = requester,
                                    prdAddress = ('ANALYZERSUMMARY', 'averageAnalysisGenerationTime_ns'))
        self.__allocator.central['averageAnalysisGenerationTime_ns'][aIdx] = aagt_ns
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ANALYZERCENTRAL', 'averageAnalysisGenerationTime_ns', aIdx), prdContent = aagt_ns)
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onAnalyzerCentralUpdate',
                           functionParams = {'updatedContents': [('averageAnalysisGenerationTime_ns', aIdx)]}, farrHandler = None)

    def __far_onCurrencyAnalysisStatusUpdate(self, requester, currencyAnalysisCode, newStatus, generationID = None):
        status = _CURRENCYANALYSIS_STATUSINTERPRETATIONS.get(newStatus)
        if status is None or not self.__allocator.isOwner(requester, currencyAnalysisCode, generationID):
            return
        if currencyAnalysisCode in self.__uncertainAnalyses:
            return
        if self.__commands:
            command = self.__commands.get(currencyAnalysisCode)
            if command is not None and command['operation'] == 'restart':
                command['latestStatus'] = status
                return
        self.__setStatus(currencyAnalysisCode, status)

    def __far_onAnalysisGeneration(self, requester, currencyAnalysisCode, linearizedAnalysis, generationID = None, paperTiming = None, nnaStatus = None):
        diagnosticTiming = self.__diagnostics.enabled()
        timingAccount = self.__currencyAnalyses.get(currencyAnalysisCode)
        accountReceivers = timingAccount is not None and bool(timingAccount.appliedAccounts)
        received_ns = time.perf_counter_ns()
        if not self.__allocator.isOwner(requester, currencyAnalysisCode, generationID):
            if diagnosticTiming:
                self.__diagnostics.observe('analysis_delivery_skipped', code=currencyAnalysisCode, reason='stale_owner')
            return
        if currencyAnalysisCode in self.__uncertainAnalyses:
            if diagnosticTiming:
                self.__diagnostics.observe('analysis_delivery_skipped', code=currencyAnalysisCode, reason='ownership_uncertain')
            return
        if self.__commands:
            command = self.__commands.get(currencyAnalysisCode)
            if command is not None and command['operation'] == 'restart':
                if diagnosticTiming:
                    self.__diagnostics.observe('analysis_delivery_skipped', code=currencyAnalysisCode, reason='restarting')
                return
        #[2]: Instances
        caCode = currencyAnalysisCode
        cas    = self.__currencyAnalyses
        las    = self.__linearizedAnalyses
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[3]: Currency Analysis Check
        if caCode not in cas:
            return
        ca        = cas[caCode]
        ca_symbol = ca.symbol
        las_ca    = las[caCode]

        #[4]: Expected Check
        la_openTime = linearizedAnalysis['OPENTIME']
        lr_klineTS = las_ca['lastReceived']
        if lr_klineTS is not None:
            #[4-1]: Timestamp Older
            if la_openTime < lr_klineTS: 
                if diagnosticTiming:
                    self.__diagnostics.observe('analysis_delivery_skipped', symbol=ca_symbol, code=caCode, reason='out_of_order')
                self.__logger(message = (f"An Analysis Result Older Than Expected Received From {caCode}."
                                         f"\n * Symbol:        {ca_symbol}"
                                         f"\n * Last Received: {lr_klineTS}"
                                         f"\n * Received:      {la_openTime}"),
                              logType = 'Warning', 
                              color   = 'light_red')
                return
            
            #[4-2]: Timestamp Same, Simply Ignore
            if lr_klineTS == la_openTime:
                if diagnosticTiming:
                    self.__diagnostics.observe('analysis_delivery_skipped', symbol=ca_symbol, code=caCode, reason='duplicate')
                return
            
            #[4-3]: Timestamp newer, and skipped expected
            klineTS_expected = func_gnitt(intervalID = KLINTERVAL, timestamp = lr_klineTS, nTicks = 1)
            if klineTS_expected < la_openTime:
                if diagnosticTiming:
                    self.__diagnostics.incident('analysis_result_gap', symbol=ca_symbol, code=caCode)
                self.__logger(message = (f"An Analysis Result Loss Detected From {caCode}."
                                         f"\n * Symbol:        {ca_symbol}"
                                         f"\n * Last Received: {lr_klineTS}"
                                         f"\n * Received:      {la_openTime}"),
                              logType = 'Warning', 
                              color   = 'light_red')
            elif diagnosticTiming:
                self.__diagnostics.recover('analysis_result_gap', symbol=ca_symbol, code=caCode)
        las_ca['lastReceived'] = la_openTime
        # Keep one latest reference even when requested history retention is zero.
        las_ca['latestAnalysis'] = linearizedAnalysis
        if lr_klineTS is not None and la_openTime == lr_klineTS + 60:
            previousTiming = las_ca.get('diagnosticTiming')
            previousReceived_ns = las_ca.get('received_ns')
            try:
                las_ca['diagnosticTiming'] = (paperTiming, received_ns, lr_klineTS, previousReceived_ns,
                                         previousTiming[3], previousTiming[4], previousTiming[5])
            except (TypeError, IndexError):
                earlierReceived_ns = (previousTiming[3] if isinstance(previousTiming, tuple)
                                      and len(previousTiming) == 4 and previousTiming[2] == lr_klineTS - 60 else None)
                las_ca['diagnosticTiming'] = (paperTiming, received_ns, lr_klineTS, previousReceived_ns,
                                         earlierReceived_ns, None, None)
        else:
            las_ca['diagnosticTiming'] = (paperTiming, received_ns, lr_klineTS, None, None, None, None)
        las_ca['received_ns'] = time.time_ns()
        if isinstance(nnaStatus, dict):
            las_ca['nnaStatus'] = {key: {name: value.get(name) for name in ('input', 'output', 'model')}
                                  for key, value in islice(nnaStatus.items(), 256)
                                  if isinstance(key, str) and isinstance(value, dict)
                                  and value.get('input') in ('ready', 'unavailable', 'unknown')
                                  and value.get('output') in ('ready', 'invalid', 'unknown')
                                  and value.get('model') in ('loaded', 'unknown')}
        else:
            las_ca.pop('nnaStatus', None)
        
        #[5]: Analysis Result Save
        las_ca_data       = las_ca['data']
        las_ca_timestamps = las_ca['timestamps']
        if la_openTime not in las_ca_data: 
            las_ca_timestamps.append(la_openTime)
        las_ca_data[la_openTime] = linearizedAnalysis

        #[6]: Expired Analysis Results Handling
        while ca.analysisHistorySize < len(las_ca_timestamps):
            del las_ca_data[las_ca_timestamps.popleft()]

        #[7]: Announcement
        timingEnabled = (accountReceivers and
                         (diagnosticTiming or received_ns is not None and self.__tmConfig.get('print_Warning', False)))
        trace = None
        timing = None
        if timingEnabled:
            trace = paper_timing.receive(linearizedAnalysis, ca_symbol, received_ns, paperTiming is not None, caCode)
        if diagnosticTiming:
            if paperTiming is not None:
                timing = self.__diagnosticTiming(paperTiming, la_openTime, received_ns)
                if trace is None:
                    trace = self.__diagnostics.trace_id(ca_symbol, la_openTime, caCode)
            if timing is None:
                self.__diagnostics.observe('analysis_tm_received', trace=trace, symbol=ca_symbol, code=caCode)
                phase = las_ca.get('diagnosticTimingPhase')
                if phase is None:
                    phase = las_ca['diagnosticTimingPhase'] = sum(ca_symbol.encode('utf-8')) % 5
                if paperTiming is not None or la_openTime % 300 == phase*60:
                    self.__diagnostics.observe('analysis_timing_unavailable', symbol=ca_symbol, code=caCode,
                                               reason='invalid_sample' if paperTiming is not None else 'eligible_sample_unobserved')
            else:
                self.__diagnostics.observe_many(self.__diagnosticTimingNames, timing,
                                               trace=trace, symbol=ca_symbol, code=caCode)
        if not accountReceivers:
            return
        try:
            self.__deliverAnalysis(ca, linearizedAnalysis, trace=trace, sampled=timing is not None)
        finally:
            if timingEnabled:
                paper_timing.forget(linearizedAnalysis)

    @staticmethod
    def __diagnosticTiming(timing, timestamp, received_ns):
        """Extract only the sampled scalar checkpoints used by diagnostics."""
        if not isinstance(timing, dict) or timing.get('openTime') != timestamp:
            return None
        start, dispatch = timing.get('generationStart_ns'), timing.get('dispatch_ns')
        samples = timing.get('samples')
        if (type(start) is not int or type(dispatch) is not int or type(received_ns) is not int
                or not 0 <= start <= dispatch <= received_ns or not isinstance(samples, dict)):
            return None
        values = [1, (received_ns-dispatch)/1e6, (dispatch-start)/1e6]
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            row = samples.get(target)
            api, stream = None, None
            if isinstance(row, (list, tuple)) and len(row) == 3:
                arrival, handled, sent = row
                if type(arrival) is int and type(handled) is int and 0 <= arrival <= handled <= start:
                    stream = (received_ns-arrival)/1e6
                    if type(sent) is int and 0 <= sent <= arrival:
                        api = (arrival-sent)/1e6
            values.extend((api, stream))
        return values

    @staticmethod
    def __paperTiming(timing, timestamp, received_ns):
        if not isinstance(timing, dict) or timing.get('openTime') != timestamp:
            return None
        start, dispatch = timing.get('generationStart_ns'), timing.get('dispatch_ns')
        if not all(type(value) is int for value in (start, dispatch, received_ns)) or not 0 <= start <= dispatch <= received_ns:
            return None
        samples = timing.get('samples')
        if not isinstance(samples, dict):
            return None
        rows = {}
        for target, label in (('kline', 'K'), ('depth', 'D'), ('aggTrade', 'A'), ('metric', 'M')):
            row = samples.get(target)
            values = {'apiToAnalyzer_ms': None, 'analyzerStreamHandling_ms': None,
                      'arrivalToGenerationStart_ms': None, 'arrivalToTradeManager_ms': None}
            if isinstance(row, (list, tuple)) and len(row) == 3:
                arrival, handled, sent = row
                if type(arrival) is int and type(handled) is int and 0 <= arrival <= handled <= start:
                    values.update(analyzerStreamHandling_ms = (handled - arrival) / 1000000,
                                  arrivalToGenerationStart_ms = (start - arrival) / 1000000,
                                  arrivalToTradeManager_ms = (received_ns - arrival) / 1000000)
                    if type(sent) is int and 0 <= sent <= arrival:
                        values['apiToAnalyzer_ms'] = (arrival - sent) / 1000000
            rows[label] = values
        return {'openTime': timestamp, 'generation_ms': (dispatch - start) / 1000000,
                'dispatchToTradeManager_ms': (received_ns - dispatch) / 1000000,
                'dataTypes': rows, 'sampleIntervalMinutes': 5}

    def __far_onAnalysisMovesResponse(self, requester, moveID, phase, result, message = '', generations = None):
        self.__allocator.onMovesResponse(requester, moveID, phase, result, message, generations)

    #Analysis Records ---------------------------------------------------------------------
    def __nextGeneration(self):
        self.__generationSequence += 1
        return self.__generationSequence

    def __setStatus(self, code, status):
        ca = self.__currencyAnalyses[code]
        ca.setStatus(status)
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('CURRENCYANALYSIS', code, 'status'), prdContent = ca.status._value_)
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onCurrencyAnalysisUpdate',
                           functionParams = {'updateType': 'UPDATE_STATUS', 'currencyAnalysisCode': code}, farrHandler = None)

    def __announceAnalysisOwner(self, code):
        ca = self.__currencyAnalyses[code]
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('CURRENCYANALYSIS', code, 'allocatedAnalyzer'), prdContent = ca.allocatedAnalyzer)
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onCurrencyAnalysisUpdate',
                           functionParams = {'updateType': 'UPDATE_ANALYZER', 'currencyAnalysisCode': code}, farrHandler = None)

    def __announceConfiguration(self, ca):
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('CURRENCYANALYSIS', ca.code, 'currencyAnalysisConfiguration'), prdContent = ca.configuration)
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onCurrencyAnalysisUpdate',
                           functionParams = {'updateType': 'UPDATE_CURRENCYANALYSISCONFIGURATION', 'currencyAnalysisCode': ca.code}, farrHandler = None)

    def __deliverAnalysis(self, ca, linearizedAnalysis, trace=None, sampled=False):
        if not ca.appliedAccounts:
            return
        receivers = ca.accountReceivers
        if receivers is None:
            receivers = tuple(ca.appliedAccounts.items())
            ca.accountReceivers = receivers
        reset = linearizedAnalysis is None
        heldAccounts = ca.heldAccounts
        diagnosticEnabled = self.__diagnostics.enabled()
        failures = getattr(self, '_CurrencyAnalyses__diagnosticDeliveryFailures', ())
        for accountID, receiver in receivers:
            if not reset and accountID in heldAccounts:
                if self.__diagnostics.enabled():
                    self.__diagnostics.observe('analysis_delivery_skipped', symbol=ca.symbol, code=ca.code, reason='account_held')
                continue
            started = time.perf_counter_ns() if diagnosticEnabled and sampled else None
            try:
                receiver(currencyAnalysisCode = ca.code, symbol = ca.symbol, linearizedAnalysis = linearizedAnalysis)
                if started is not None:
                    self.__diagnostics.observe('tm_account_delivery_ms', (time.perf_counter_ns()-started)/1e6,
                                               trace=trace,
                                               symbol=ca.symbol, code=ca.code)
                if diagnosticEnabled and (ca.code, accountID) in failures:
                    failures.remove((ca.code, accountID))
                    if not any(code == ca.code for code, _ in failures):
                        self.__diagnostics.recover('analysis_account_delivery_failed', symbol=ca.symbol, code=ca.code)
                if reset and heldAccounts:
                    heldAccounts.discard(accountID)
            except Exception as error:
                if diagnosticEnabled:
                    if not hasattr(self, '_CurrencyAnalyses__diagnosticDeliveryFailures'):
                        self.__diagnosticDeliveryFailures = set()
                        failures = self.__diagnosticDeliveryFailures
                    if (ca.code, accountID) not in failures:
                        failures.add((ca.code, accountID))
                        self.__diagnostics.observe('analysis_delivery_error', symbol=ca.symbol, code=ca.code, reason=type(error).__name__)
                        self.__diagnostics.incident('analysis_account_delivery_failed', symbol=ca.symbol, code=ca.code)
                if reset:
                    heldAccounts.add(accountID)
                message = f'Account analysis delivery failed for {ca.code}, account {accountID}: {error}'
                self.__logger(message, 'Error', 'light_red')

    def __resetAnalysis(self, code, status):
        ca = self.__currencyAnalyses[code]
        result = self.__linearizedAnalyses[code]
        result['data'].clear()
        result['timestamps'].clear()
        result['lastReceived'] = None
        result.pop('diagnosticTiming', None)
        result.pop('received_ns', None)
        result.pop('latestAnalysis', None)
        result.pop('nnaStatus', None)
        self.__deliverAnalysis(ca, None)
        self.__setStatus(code, status)

    def __readCurrencyAnalysisList(self):
        try:
            with open(self.__path_cal, 'r', encoding = 'utf-8') as f:
                cal = json.load(f)
        except FileNotFoundError:
            cal = dict()
        except Exception as error:
            self.__logger(f'Currency analysis list read failed: {error}\n{traceback.format_exc()}', 'Error', 'light_red')
            return
        for code, ca in cal.items():
            self.__addCurrencyAnalysis(code, ca['currencySymbol'], ca['currencyAnalysisConfigurationCode'], True)
        self.__saveCurrencyAnalysisList()

    def __saveCurrencyAnalysisList(self):
        self.__path_cal.parent.mkdir(parents = True, exist_ok = True)
        descriptors = {code: {'currencySymbol': ca.symbol, 'currencyAnalysisConfigurationCode': ca.configCode}
                       for code, ca in self.__currencyAnalyses.items()}
        try:
            with open(self.__path_cal, 'w', encoding = 'utf-8') as f:
                json.dump(descriptors, f, indent = 4)
        except Exception as error:
            self.__logger(f'Currency analysis list save failed: {error}\n{traceback.format_exc()}', 'Error', 'light_red')

    def __response(self, operation, code, result, message):
        response = {'result': result, 'responseOn': operation.upper() + 'CURRENCYANALYSIS', 'message': message}
        if operation != 'add':
            response['currencyAnalysisCode'] = code
        return response

    def __initialStatus(self, symbol, configuration):
        info = self.__currencies.get(symbol)
        if info is None:
            return CurrencyAnalysisStatus.CURRENCYNOTFOUND
        server = info['info_server']
        if server is None or server['status'] != 'TRADING':
            return CurrencyAnalysisStatus.WAITINGTRADING
        return CurrencyAnalysisStatus.CONFIGNOTFOUND if configuration is None else CurrencyAnalysisStatus.WAITINGSTREAM

    def __lifecycleBlocked(self, code):
        return self.__allocator.busy or code in self.__commands

    #Lifecycle Commands -------------------------------------------------------------------
    def __addCurrencyAnalysis(self, code, symbol, configCode, isImport, requester = None, requestID = None):
        if self.__allocator.busy:
            return self.__respond(requester, requestID, self.__response('add', code, False, 'Analyzer placement is in progress.'))
        if not isImport and not self.__allocator.liveNames():
            return self.__respond(requester, requestID, self.__response('add', code, False, 'No live Analyzer is available.'))
        if code is None:
            index = 0
            while f'UAC{index}' in self.__currencyAnalyses:
                index += 1
            code = f'UAC{index}'
        if code in self.__currencyAnalyses:
            self.__logger(f"Currency Analysis '{code}' Add Failed. 'The Analysis Code Already Exists'", 'Warning', 'light_red')
            return self.__respond(requester, requestID, self.__response('add', code, False, f"Currency Analysis '{code}' Add Failed. 'The Analysis Code Already Exists'"))
        configuration = self.__caConfigs.getConfiguration(code = configCode)
        status = self.__initialStatus(symbol, configuration)
        ca = CurrencyAnalysisRecord(code, symbol, configCode, configuration, status)
        self.__currencyAnalyses[code] = ca
        self.__currencyAnalyses_bySymbol.setdefault(symbol, set()).add(code)
        self.__linearizedAnalyses[code] = {'data': dict(), 'timestamps': deque(), 'lastReceived': None}
        if configuration is not None:
            self.__caConfigs.attachCurrencyAnalysis(code = configCode, caCode = code)
        self.__updates.append({'type': 'NEW', 'code': code})
        self.__allocator.register(code)
        if not isImport:
            self.__saveCurrencyAnalysisList()
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('CURRENCYANALYSIS', code), prdContent = ca.descriptor())
            self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onCurrencyAnalysisUpdate',
                               functionParams = {'updateType': 'ADDED', 'currencyAnalysisCode': code}, farrHandler = None)
        if status != CurrencyAnalysisStatus.WAITINGSTREAM:
            if not isImport:
                self.__logger(f"Currency Analysis '{code}' Successfully Added!", 'Update', 'light_green')
            return self.__respond(requester, requestID, self.__response('add', code, True, f"Currency Analysis '{code}' Successfully Added!"))
        return self.__startExecution(ca, 'add', requester, requestID)

    def __startExecution(self, ca, operation, requester = None, requestID = None, configuration = None):
        previousGeneration = ca.generationID
        ca.generationID = self.__nextGeneration()
        owner = self.__allocator.allocate(ca.code)
        if owner is None:
            self.__setStatus(ca.code, CurrencyAnalysisStatus.ERROR)
            return self.__respond(requester, requestID, self.__response(operation, ca.code, False, 'No live Analyzer is available; analysis is marked ERROR.'))
        parameters = {'currencyAnalysisCode': ca.code, 'currencySymbol': ca.symbol,
                      'currencyAnalysisConfigurationCode': ca.configCode,
                      'currencyAnalysisConfiguration': ca.configuration if configuration is None else configuration,
                      'generationID': ca.generationID}
        return self.__sendCommand(ca, operation, owner, 'addCurrencyAnalysis', parameters, requester, requestID,
                                  previousGeneration, configuration)

    def __restartCurrencyAnalysis(self, code, requester = None, requestID = None):
        if self.__lifecycleBlocked(code):
            return self.__respond(requester, requestID, self.__response('restart', code, False, 'Analyzer placement or lifecycle command is in progress.'))
        ca = self.__currencyAnalyses.get(code)
        if ca is None:
            return self.__respond(requester, requestID, self.__response('restart', code, False, f"Currency Analysis '{code}' Restart Failed. Currency Analysis Does Not Exist."))
        self.setLiveAnalyzerNames(self.__allocator.liveNames())
        if code in self.__uncertainAnalyses and ca.allocatedAnalyzer is not None:
            return self.__reconcileCommand(ca, 'restart', requester, requestID)
        self.__uncertainAnalyses.discard(code)
        configuration = self.__caConfigs.getConfiguration(code = ca.configCode)
        if configuration is None:
            return self.__respond(requester, requestID, self.__response('restart', code, False, f"Currency Analysis Configuration '{ca.configCode}' Not Found."))
        if ca.allocatedAnalyzer is None and ca.status != CurrencyAnalysisStatus.ERROR:
            return self.__respond(requester, requestID, self.__response('restart', code, False, f"Currency Analysis '{code}' Restart Failed. No Analyzer Allocated."))
        if ca.allocatedAnalyzer is None:
            return self.__startExecution(ca, 'restart', requester, requestID, configuration)
        previousGeneration = ca.generationID
        ca.generationID = self.__nextGeneration()
        owner = self.__allocator.analyzers[ca.allocatedAnalyzer]['processName']
        return self.__sendCommand(ca, 'restart', owner, 'restartCurrencyAnalysis',
                                  {'currencyAnalysisCode': code, 'currencyAnalysisConfiguration': configuration,
                                   'generationID': ca.generationID, 'expectedGenerationID': previousGeneration}, requester, requestID,
                                  previousGeneration, configuration)

    def __removeCurrencyAnalysis(self, code, requester = None, requestID = None):
        if self.__lifecycleBlocked(code):
            return self.__respond(requester, requestID, self.__response('remove', code, False, 'Analyzer placement or lifecycle command is in progress.'))
        ca = self.__currencyAnalyses.get(code)
        if ca is None:
            return self.__respond(requester, requestID, self.__response('remove', code, False, f"Currency Analysis '{code}' Removal Failed. Currency Analysis Does Not Exist."))
        if ca.appliedAccounts:
            accounts = ', '.join(f"'{accountID}'" for accountID in ca.appliedAccounts)
            return self.__respond(requester, requestID, self.__response('remove', code, False, f"Currency Analysis '{code}' Removal Failed. 'There Exist 1 Or More Attached Accounts [{accounts}]'"))
        if code in self.__uncertainAnalyses and ca.allocatedAnalyzer is not None:
            return self.__reconcileCommand(ca, 'remove', requester, requestID)
        if ca.allocatedAnalyzer is None:
            self.__deleteAnalysis(ca)
            return self.__respond(requester, requestID, self.__response('remove', code, True, f"Currency Analysis '{code}' Successfully Removed!"))
        owner = self.__allocator.analyzers[ca.allocatedAnalyzer]['processName']
        return self.__sendCommand(ca, 'remove', owner, 'removeCurrencyAnalysis',
                                  {'currencyAnalysisCode': code, 'generationID': ca.generationID}, requester, requestID)

    def __deleteAnalysis(self, ca):
        self.__uncertainAnalyses.discard(ca.code)
        self.__allocator.unregister(ca.code)
        if ca.configCode is not None:
            self.__caConfigs.detachCurrencyAnalysis(code = ca.configCode, caCode = ca.code)
        del self.__currencyAnalyses[ca.code]
        del self.__linearizedAnalyses[ca.code]
        codes = self.__currencyAnalyses_bySymbol[ca.symbol]
        codes.remove(ca.code)
        if not codes:
            del self.__currencyAnalyses_bySymbol[ca.symbol]
        self.__saveCurrencyAnalysisList()
        self.__ipcA.sendPRDREMOVE(targetProcess = 'GUI', prdAddress = ('CURRENCYANALYSIS', ca.code))
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onCurrencyAnalysisUpdate',
                           functionParams = {'updateType': 'REMOVED', 'currencyAnalysisCode': ca.code}, farrHandler = None)

    def __reconcileCommand(self, ca, operation, requester, requestID):
        owner = self.__allocator.analyzers[ca.allocatedAnalyzer]['processName']
        command = {'record': ca, 'operation': operation, 'owner': owner, 'generationID': ca.generationID,
                   'requester': requester, 'requestID': requestID, 'workerRequestID': None,
                   'previousGeneration': ca.generationID, 'configuration': ca.configuration,
                   'deadline': None, 'query': True}
        self.__commands[ca.code] = command
        def onResponse(responder, responseID, result):
            if self.__commands.get(ca.code) is not command:
                return
            expectedID = command['workerRequestID']
            if responder != owner or (expectedID is not None and responseID != expectedID):
                return
            command['acknowledged'] = True
            if not self.__allocator.isOwner(owner, ca.code, command['generationID']):
                self.__finishCommand(command, False, 'Analyzer ownership changed during generation query.')
                return
            valid = (isinstance(result, dict) and result.get('result') is True
                     and result.get('currencyAnalysisCode') == ca.code
                     and type(result.get('exists')) is bool)
            exists = result.get('exists') if valid else None
            generation = result.get('generationID') if valid else None
            if not valid or (exists and (type(generation) is not int or generation <= 0)) or (not exists and generation is not None):
                self.__finishCommand(command, False, 'Analyzer generation query failed validation.')
                return
            del self.__commands[ca.code]
            self.__uncertainAnalyses.discard(ca.code)
            if exists:
                ca.generationID = generation
                self.__generationSequence = max(self.__generationSequence, generation)
            else:
                self.__allocator.deallocate(ca.code)
                self.__setStatus(ca.code, CurrencyAnalysisStatus.ERROR)
            if operation == 'restart':
                command['result'] = self.__restartCurrencyAnalysis(ca.code, requester, requestID)
            else:
                command['result'] = self.__removeCurrencyAnalysis(ca.code, requester, requestID)
        try:
            workerRequestID = self.__ipcA.sendFAR(targetProcess = owner, functionID = 'getCurrencyAnalysisGeneration',
                                                 functionParams = {'currencyAnalysisCode': ca.code}, farrHandler = onResponse)
            command['workerRequestID'] = workerRequestID
            if workerRequestID is None and self.__commands.get(ca.code) is command:
                self.__finishCommand(command, False, 'Analyzer generation query could not be sent.')
        except Exception as error:
            if self.__commands.get(ca.code) is command:
                self.__finishCommand(command, False, f'Analyzer generation query could not be sent: {error}')
        if 'result' in command:
            return command['result']
        return self.__response(operation, ca.code, None, 'Awaiting Analyzer generation query.')

    def __sendCommand(self, ca, operation, owner, functionID, parameters, requester, requestID,
                      previousGeneration = None, configuration = None):
        command = {'record': ca, 'operation': operation, 'owner': owner, 'generationID': ca.generationID,
                   'requester': requester, 'requestID': requestID, 'workerRequestID': None,
                   'previousGeneration': previousGeneration, 'configuration': configuration,
                   'previousStatus': ca.status,
                   'deadline': None}
        self.__commands[ca.code] = command
        def onResponse(responder, responseID, result):
            if self.__commands.get(ca.code) is not command:
                return
            expectedID = command['workerRequestID']
            if responder != owner or (expectedID is not None and responseID != expectedID):
                return
            command['acknowledged'] = True
            if not self.__allocator.isOwner(responder, ca.code, command['generationID']):
                self.__finishCommand(command, False, 'Analyzer ownership changed before acknowledgment.')
                return
            validResult = (isinstance(result, dict)
                           and type(result.get('generationID')) is type(command['generationID'])
                           and result.get('generationID') == command['generationID'])
            success = validResult and result.get('result') is True
            command['rejected'] = validResult and result.get('result') is False
            if command['rejected'] and type(result.get('exists')) is bool:
                currentGeneration = result.get('currentGenerationID')
                if result['exists'] is False and currentGeneration is None:
                    command['failureState'] = 'absent'
                elif (result['exists'] is True and type(currentGeneration) is int
                      and currentGeneration == (previousGeneration if operation == 'restart' else ca.generationID)):
                    command['failureState'] = 'retained' if result.get('disposed') is False else 'known'
            message = result.get('message', '') if isinstance(result, dict) else str(result)
            self.__finishCommand(command, success, message or 'Analyzer command failed.')
        try:
            workerRequestID = self.__ipcA.sendFAR(targetProcess = owner, functionID = functionID,
                                                 functionParams = parameters, farrHandler = onResponse)
            command['workerRequestID'] = workerRequestID
            if workerRequestID is None and self.__commands.get(ca.code) is command:
                self.__finishCommand(command, False, 'Analyzer command could not be sent.')
        except Exception as error:
            if self.__commands.get(ca.code) is command:
                self.__finishCommand(command, False, f'Analyzer command could not be sent: {error}')
        # The actual caller receives sendFARR only from completion. Direct calls retain a reviewable return.
        if 'result' in command:
            return command['result']
        return self.__response(operation, ca.code, None, 'Awaiting Analyzer acknowledgment.')

    def __finishCommand(self, command, success, message):
        ca = command['record']
        if self.__commands.get(ca.code) is not command:
            return
        del self.__commands[ca.code]
        workerRequestID = command['workerRequestID']
        if workerRequestID is not None and not command.get('acknowledged'):
            self.__ipcA.cancelFAR(workerRequestID)
        current = self.__currencyAnalyses.get(ca.code)
        success = success and current is ca and ca.generationID == command['generationID']
        operation = command['operation']
        if success and operation == 'remove':
            self.__deleteAnalysis(ca)
        elif success and operation == 'restart':
            ca.configuration = command['configuration']
            self.__resetAnalysis(ca.code, command.get('latestStatus', CurrencyAnalysisStatus.WAITINGSTREAM))
            self.__announceConfiguration(ca)
        elif not success and current is ca:
            state = command.get('failureState')
            if state == 'retained' and operation == 'restart':
                ca.generationID = command['previousGeneration']
                self.__uncertainAnalyses.discard(ca.code)
                if ca.status != command['previousStatus']:
                    self.__setStatus(ca.code, command['previousStatus'])
            else:
                if state == 'absent':
                    self.__allocator.deallocate(ca.code)
                elif state in ('known', 'retained') and operation == 'restart':
                    ca.generationID = command['previousGeneration']
                if state is not None or ca.allocatedAnalyzer is None:
                    self.__uncertainAnalyses.discard(ca.code)
                else:
                    # Unknown outcomes retain their owner until an explicit generation query.
                    self.__uncertainAnalyses.add(ca.code)
                self.__setStatus(ca.code, CurrencyAnalysisStatus.ERROR)
        if success:
            verb = {'add': 'Added', 'restart': 'Restarted', 'remove': 'Removed'}[operation]
            message = f"Currency Analysis '{ca.code}' Successfully {verb}!"
            if operation == 'add':
                self.__logger(message, 'Update', 'light_green')
        else:
            self.__logger(f"Currency Analysis '{ca.code}' {operation} failed: {message}", 'Error', 'light_red')
        result = self.__response(operation, ca.code, success, message)
        command['result'] = result
        self.__respond(command['requester'], command['requestID'], result)
        self.__placementFinished()

    def __processCommands(self):
        if not self.__commands:
            if self.__uncertainAnalyses:
                self.__clearDeadUncertainty()
            return
        live = self.__allocator.liveNames()
        for command in tuple(self.__commands.values()):
            ca = command['record']
            if command['deadline'] is None:
                command['deadline'] = time.monotonic() + _ANALYSIS_COMMAND_TIMEOUT_S
            if command['owner'] not in live:
                self.__allocator.setLiveAnalyzerNames(live, force = True)
                self.__finishCommand(command, False, 'Analyzer exited before acknowledgment.')
            elif self.__currencyAnalyses.get(ca.code) is not ca or ca.generationID != command['generationID']:
                self.__finishCommand(command, False, 'Analyzer command was superseded.')
            elif time.monotonic() >= command['deadline']:
                self.__finishCommand(command, False, 'Analyzer acknowledgment timed out.')

    #External Handlers --------------------------------------------------------------------
    def setAnalyzerLiveness(self, provider):
        self.__allocator.setAnalyzerLiveness(provider)
        if self.__uncertainAnalyses:
            self.__clearDeadUncertainty()
        self.__processCommands()

    def setLiveAnalyzerNames(self, names, force = False):
        self.__allocator.setLiveAnalyzerNames(names, force)
        if self.__uncertainAnalyses:
            self.__clearDeadUncertainty()
        self.__processCommands()

    def __clearDeadUncertainty(self):
        live = self.__allocator.liveNames()
        for code in tuple(self.__uncertainAnalyses):
            ca = self.__currencyAnalyses.get(code)
            owner = None if ca is None else ca.allocatedAnalyzer
            if owner is None:
                self.__uncertainAnalyses.discard(code)
            elif self.__allocator.analyzers[owner]['processName'] not in live:
                self.__allocator.setLiveAnalyzerNames(live, force = True)
                self.__uncertainAnalyses.discard(code)

    def resizeAnalyzers(self, analyzerProcessNames, onComplete):
        self.__allocator.resizeAnalyzers(analyzerProcessNames, onComplete)

    def rebalanceAnalyzers(self, onComplete):
        self.__allocator.rebalanceAnalyzers(onComplete)

    def processAnalyzerMoves(self):
        self.__processCommands()
        self.__allocator.processAnalyzerMoves()

    def getAnalyzerMoveStatus(self):
        return self.__allocator.getAnalyzerMoveStatus()

    def resumeAnalyzerMoves(self):
        return self.__allocator.resumeAnalyzerMoves()

    def __placementFinished(self):
        if self.__allocator.busy or not self.__deferredPlacementUpdates:
            return
        updates = self.__deferredPlacementUpdates
        self.__deferredPlacementUpdates = deque()
        while updates:
            update = updates.popleft()
            if update[0] == 'currency':
                self.onCurrencyStatusUpdate(*update[1:])
            else:
                self.onNewCurrencyAnalysisConfiguration(update[1])

    def __deferPlacementUpdate(self, update):
        if update not in self.__deferredPlacementUpdates:
            self.__deferredPlacementUpdates.append(update)

    def onCurrencyStatusUpdate(self, symbol, status):
        if self.__allocator.busy:
            self.__deferPlacementUpdate(('currency', symbol, status))
            return
        for code in tuple(self.__currencyAnalyses_bySymbol.get(symbol, ())):
            ca = self.__currencyAnalyses[code]
            if ca.status not in (CurrencyAnalysisStatus.CURRENCYNOTFOUND, CurrencyAnalysisStatus.WAITINGTRADING):
                continue
            if code in self.__commands:
                self.__deferPlacementUpdate(('currency', symbol, status))
                continue
            if status == 'TRADING':
                newStatus = CurrencyAnalysisStatus.CONFIGNOTFOUND if ca.configuration is None else CurrencyAnalysisStatus.WAITINGSTREAM
            else:
                newStatus = CurrencyAnalysisStatus.WAITINGTRADING
            self.__setStatus(code, newStatus)
            if newStatus == CurrencyAnalysisStatus.WAITINGSTREAM:
                self.__startExecution(ca, 'add')

    def onNewCurrencyAnalysisConfiguration(self, cacCode):
        if self.__allocator.busy:
            self.__deferPlacementUpdate(('configuration', cacCode))
            return
        configuration = self.__caConfigs.getConfiguration(code = cacCode)
        if configuration is None:
            return
        for code, ca in tuple(self.__currencyAnalyses.items()):
            if ca.configCode != cacCode or ca.configuration is not None:
                continue
            if code in self.__commands:
                self.__deferPlacementUpdate(('configuration', cacCode))
                continue
            ca.configuration = configuration
            self.__caConfigs.attachCurrencyAnalysis(code = cacCode, caCode = code)
            self.__announceConfiguration(ca)
            if ca.status == CurrencyAnalysisStatus.CONFIGNOTFOUND:
                status = self.__initialStatus(ca.symbol, configuration)
                self.__setStatus(code, status)
                if status == CurrencyAnalysisStatus.WAITINGSTREAM:
                    self.__startExecution(ca, 'add')

    def getStatus(self, code = None):
        analyzers = self.__allocator.analyzers
        if code is not None:
            ca = self.__currencyAnalyses.get(code)
            if ca is None:
                return []
            return [{'code': ca.code, 'symbol': ca.symbol, 'status': ca.status._value_,
                     'analyzer': analyzers[ca.allocatedAnalyzer]['processName'] if ca.allocatedAnalyzer is not None else None}]
        return [{'code': ca.code, 'symbol': ca.symbol, 'status': ca.status._value_,
                 'analyzer': analyzers[ca.allocatedAnalyzer]['processName'] if ca.allocatedAnalyzer is not None else None}
                for ca in self.__currencyAnalyses.values()]

    def getDiagnosticStatus(self, symbols = None, code = None, strategyInputs = None):
        """Return bounded, on-demand analysis readiness without exposing histories."""
        import math
        from numbers import Real
        from common.market_analysis.analyzers import constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration

        selected = None if symbols is None else set(symbols)
        isfinite = math.isfinite
        def finiteValue(value):
            if value is None:
                return False
            valueType = type(value)
            if valueType is float or valueType is int:
                return isfinite(value)
            return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
        items = []
        for ca in self.__currencyAnalyses.values():
            if (code is not None and ca.code != code) or (selected is not None and ca.symbol not in selected):
                continue
            state = self.__linearizedAnalyses.get(ca.code, {})
            timestamp = state.get('lastReceived')
            latest = state.get('data', {}).get(timestamp, state.get('latestAnalysis', {}))
            now_ns = time.time_ns()
            received_ns = state.get('received_ns') if timestamp is not None else None
            timing = state.get('diagnosticTiming')
            timingLength = len(timing) if isinstance(timing, tuple) else 0
            previousReceived_ns = (timing[3] if timestamp is not None
                                   and timingLength in (4, 7) and timing[2] == timestamp - 60 else None)
            earlierReceived_ns = ()
            if timingLength == 7 and type(previousReceived_ns) is int and type(timing[4]) is int:
                earlierCount = 5
                if type(timing[5]) is int:
                    earlierCount = 7 if type(timing[6]) is int else 6
                earlierReceived_ns = timing[4:earlierCount]
            timing = (self.__paperTiming(timing[0], timestamp, timing[1])
                      if timestamp is not None and timingLength in (2, 4, 7) else None)
            chronological = ('empty' if timestamp is None else
                             'future' if timestamp > now_ns / 1000000000 else
                             'stale' if now_ns / 1000000000 - timestamp > 180 else 'current')
            closeToReceive = ((received_ns - (timestamp + 60) * 1000000000) / 1000000
                              if type(timestamp) in (int, float) and type(received_ns) is int else None)
            configuration = ca.configuration or {}
            configurationKnown = ca.configuration is not None
            generalCodes, nnaCodes = [], []
            for interval, settings in configuration.items():
                if type(interval) is not int:
                    continue
                parameters, invalid = constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(settings)
                if invalid or parameters is None:
                    configurationKnown = False
                    continue
                for indicatorCode in parameters:
                    (nnaCodes if indicatorCode.startswith('NNA_') else generalCodes).append(str(interval) + '_' + indicatorCode)
            for indicatorCode, settings in configuration.get('combined', {}).items():
                (nnaCodes if settings.get('analysisType') == 'NNA' else generalCodes).append('combined_' + indicatorCode)
            nna = []
            for indicatorCode in nnaCodes:
                key = indicatorCode + '_NNA'
                value = latest.get(key)
                finite = finiteValue(value)
                observed = state.get('nnaStatus', {}).get(key, {})
                nna.append({'key': key, 'value': float(value) if finite else None,
                            'inputStatus': observed.get('input', 'ready_inferred' if finite else 'unknown'),
                            'outputStatus': observed.get('output', 'ready' if finite else 'missing'),
                            'modelStatus': observed.get('model', 'unknown')})
            missingGeneralIndicators = []
            readyGeneral = 0
            for indicatorCode in generalCodes:
                ready = any(key.startswith(indicatorCode + '_') and finiteValue(value)
                            for key, value in latest.items())
                if ready:
                    readyGeneral += 1
                else:
                    missingGeneralIndicators.append(indicatorCode)
            closePriceReady = finiteValue(latest.get('KLINE_CLOSEPRICE')) and latest['KLINE_CLOSEPRICE'] > 0
            strategyInputsReady = {
                'MMACDDEFAULT': finiteValue(latest.get('0_MMACD_MSDELTAABSMAREL')),
                'SPDDEFAULT': finiteValue(latest.get('0_SWING_0_LSPRICE')) and latest['0_SWING_0_LSPRICE'] > 0
                              and latest.get('0_SWING_0_LSTYPE') in (-1, 1)
                              and closePriceReady,
                'example_momentum': closePriceReady}
            if strategyInputs is not None:
                knownReadiness = strategyInputsReady
                strategyInputsReady = {}
                for strategy, inputs in strategyInputs.items():
                    declared = (isinstance(inputs, (list, tuple))
                                and all(isinstance(key, str) and key for key in inputs))
                    strategyInputsReady[strategy] = ((knownReadiness[strategy] if strategy in knownReadiness
                                                      else all(finiteValue(latest.get(key)) for key in inputs))
                                                     if declared else None)
            owner = ca.allocatedAnalyzer
            analyzer = self.__allocator.analyzers[owner]['processName'] if owner is not None else None
            average = self.__allocator.central['averageAnalysisGenerationTime_ns'].get(owner)
            if not finiteValue(average):
                average = None
            items.append({'code': ca.code, 'symbol': ca.symbol, 'configurationCode': ca.configCode,
                          'status': ca.status._value_, 'analyzer': analyzer,
                          'appliedAccounts': sorted(ca.appliedAccounts), 'lastReceived': timestamp,
                          'received_ns': received_ns, 'previousReceived_ns': previousReceived_ns,
                          'freshness': chronological, 'timing': timing,
                          'paperReceived_ns': received_ns, 'chronologicalStatus': chronological,
                          'paperPrevReceived_ns': previousReceived_ns,
                          'paperTiming': timing,
                          'paperTimingSampleIntervalMinutes': 5,
                          'barCloseToReceive_ms': closeToReceive,
                          'latestOutputTimestamp': latest.get('OPENTIME'), 'nna': nna,
                          'nnaReady': bool(nna) and all(item['value'] is not None for item in nna),
                          'nnaInputStatus': ('unknown' if not configurationKnown else 'not_required' if not nna else
                              'unavailable' if any(item['inputStatus'] == 'unavailable' for item in nna) else
                              'ready' if all(item['inputStatus'] in ('ready', 'ready_inferred') for item in nna) else 'unknown'),
                          'nnaOutputStatus': ('unknown' if not configurationKnown else 'not_required' if not nna else
                              'invalid' if any(item['outputStatus'] == 'invalid' for item in nna) else
                              'ready' if all(item['value'] is not None for item in nna) else 'missing'),
                          'generalIndicatorCount': len(generalCodes),
                          'generalIndicatorsReady': readyGeneral,
                          'missingGeneralIndicators': missingGeneralIndicators,
                          'strategyInputsReady': strategyInputsReady,
                          'strategyInputsStatus': ('unknown' if not strategyInputsReady or
                              any(value is None for value in strategyInputsReady.values()) else 'declared'),
                          'averageAnalysisGenerationTime_ns': average})
            if earlierReceived_ns:
                items[-1]['paperEarlierReceived_ns'] = earlierReceived_ns
        return items

    def getPaperTestStatus(self, symbols = None, measurement = False):
        """Compatibility view for the explicitly named paper monitor."""
        return [row for row in self.getDiagnosticStatus(symbols = symbols)
                if row['code'].startswith('PAPER_') or (measurement is True
                    and row['code'] == 'MEASUREMENT_RKLB_ANALYSIS' and row['symbol'] == 'RKLBUSDT')]

    def getUpdates(self):
        updates = self.__updates.copy()
        self.__updates.clear()
        return updates

    def exists(self, code):
        return code in self.__currencyAnalyses

    def getCurrencyAnalysisSymbol(self, code):
        ca = self.__currencyAnalyses.get(code)
        return None if ca is None else ca.symbol

    def getLinearizedAnalysis(self, code, count = None):
        las_ca = self.__linearizedAnalyses.get(code)
        if las_ca is None:
            return None
        las_ca_data = las_ca['data']
        if count is None:
            return deque(las_ca_data[ts] for ts in las_ca['timestamps'])
        result = deque(las_ca_data[ts] for ts in islice(reversed(las_ca['timestamps']), count))
        result.reverse()
        return result

    def isAttached(self, code, accountID):
        ca = self.__currencyAnalyses.get(code)
        return ca is not None and accountID in ca.appliedAccounts

    def attachAccount(self, code, accountID, receiver, analysisHistorySize = DEFAULT_ANALYSIS_HISTORY_SIZE):
        ca = self.__currencyAnalyses.get(code)
        if ca is not None:
            if self.__commands:
                command = self.__commands.get(code)
                if command is not None and command['operation'] == 'remove':
                    self.__logger(f'Account {accountID} attachment refused while removing analysis {code}.', 'Warning', 'light_red')
                    return False
            ca.attachAccount(accountID, receiver)
            self.updateAccountAnalysisHistorySize(code, accountID, analysisHistorySize)

    def updateAccountAnalysisHistorySize(self, code, accountID, analysisHistorySize):
        ca = self.__currencyAnalyses.get(code)
        if ca is None or accountID not in ca.appliedAccounts:
            return
        ca.accountAnalysisHistorySizes[accountID] = analysisHistorySize
        self.__updateAnalysisHistorySize(ca)

    def __updateAnalysisHistorySize(self, ca):
        ca.analysisHistorySize = max(ca.accountAnalysisHistorySizes.values(), default = DEFAULT_ANALYSIS_HISTORY_SIZE)
        result = self.__linearizedAnalyses[ca.code]
        timestamps = result['timestamps']
        data = result['data']
        while ca.analysisHistorySize < len(timestamps):
            del data[timestamps.popleft()]

    def detachAccount(self, code, accountID):
        ca = self.__currencyAnalyses.get(code)
        if ca is not None:
            ca.detachAccount(accountID)
            ca.accountAnalysisHistorySizes.pop(accountID, None)
            self.__updateAnalysisHistorySize(ca)

    def __logger(self, message, logType, color):
        if logType != 'Error' and not self.__tmConfig[f'print_{logType}']:
            return
        time_str = datetime.fromtimestamp(time.time()).strftime('%Y/%m/%d %H:%M:%S')
        msg = f'[TRADEMANAGER-CAWORKER-{time_str}] {message}'
        if logType == 'Error':
            _LOGGER.error(msg)
            return
        print(termcolor.colored(msg, color))
