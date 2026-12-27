#ATM Modules
from common.comm import ipc
from common import diagnostics
from common.trade_strat.strategy_loader import getDeclaredAnalysisInputs
from live.core.trading.analyzer_control import AnalyzerControl
import constants
from live.core.trading.trade_configurations                      import TradeConfigurations
from live.core.market_analysis.currency_analysis_configurations  import CurrencyAnalysisConfigurations
from live.core.market_analysis.currency_analyses                 import CurrencyAnalyses
from live.core.trading.accounts.accounts                         import Accounts
from live.core.trading.paper.virtual_server                      import VirtualServer
from live.core.trading.accounts.account_storage                  import AccountStorage

#Python Modules
import time
import termcolor
import json
import os
import traceback
from datetime import datetime
from itertools import islice

#Constants
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

class TradeManager:
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, ipcA, analyzerProcessNames, analyzerPool = None):
        print(termcolor.colored("   Initializing", 'green'), termcolor.colored("TRADEMANAGER Manager", 'light_blue'), termcolor.colored("--------------------------------------------------------------------------------------------------------------", 'green'))
        
        #[1]: System
        self.path_project = path_project
        self.ipcA         = ipcA
        self.__analyzerPool = analyzerPool
        self.__config_TradeManager = {'print_Update':  True,
                                      'print_Warning': True,
                                      'print_Error':   True}
        self.__readTradeManagerConfig()
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CONFIGURATION', prdContent = self.__config_TradeManager.copy())

        #[2]: Market Currencies
        self.__currencies           = dict()
        self.__currencies_lastKline = dict()

        #[3]: Trade Configurations
        self.__tradeConfigurations = TradeConfigurations(path_project = path_project, 
                                                         ipcA         = ipcA, 
                                                         tmConfig     = self.__config_TradeManager)

        #[4]: Currency Analysis Configurations
        self.__currencyAnalysisConfigurations = CurrencyAnalysisConfigurations(path_project = path_project, 
                                                                               ipcA         = ipcA, 
                                                                               tmConfig     = self.__config_TradeManager)

        #[5]: Currency Analyses
        self.__currencyAnalyses = CurrencyAnalyses(path_project                   = path_project, 
                                                   ipcA                           = ipcA, 
                                                   tmConfig                       = self.__config_TradeManager, 
                                                   analyzerProcessNames           = analyzerProcessNames,
                                                   currencies                     = self.__currencies,
                                                   currencyAnalysisConfigurations = self.__currencyAnalysisConfigurations)

        #[6]: Asynchronous Account Storage, Accounts & Virtual Server
        self.__accountStorage = AccountStorage(path_project = path_project,
                                              tmConfig     = self.__config_TradeManager,
                                              ipcA         = ipcA)
        self.__accountStorage.start()
        try:
            if self.__analyzerPool is not None:
                result = self.__analyzerPool.start(analyzerProcessNames)
                if not result.get('result'):
                    raise RuntimeError(result.get('message', 'Analyzer initialization failed'))
            self.__analyzerControl = AnalyzerControl(path_project, analyzerPool, self.__currencyAnalyses)
            self.__virtualServer = VirtualServer(tmConfig   = self.__config_TradeManager,
                                                 currencies = self.__currencies)
            self.__accounts = Accounts(accountStorage       = self.__accountStorage,
                                       ipcA                 = ipcA,
                                       tmConfig             = self.__config_TradeManager,
                                       currencies           = self.__currencies,
                                       currencies_lastKline = self.__currencies_lastKline,
                                       virtualServer        = self.__virtualServer,
                                       currencyAnalyses     = self.__currencyAnalyses,
                                       tradeConfigurations  = self.__tradeConfigurations)

            #[7]: FAR Registration
            self.ipcA.addFARHandler('onCurrenciesUpdate',    self.__far_onCurrenciesUpdate,    executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #DATAMANAGER
            self.ipcA.addFARHandler('updateConfiguration',   self.__far_updateConfiguration,   executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #GUI
            self.ipcA.addFARHandler('onKlineStreamReceival', self.__far_onKlineStreamReceival, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
            self.ipcA.addFARHandler('onDepthStreamReceival', self.__far_onDepthStreamReceival, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True) #BINANCEAPI
            self.ipcA.addDummyFARHandler(functionID = 'onAggTradeStreamReceival')                                                                              #BINANCEAPI
            self.ipcA.addDummyFARHandler(functionID = 'onMetricStreamReceival')                                                                                #BINANCEAPI

            self.__registerAnalyzerHandlers()

            #[8]: Process Control
            self.__processLoopContinue = True
        except Exception:
            try:
                if self.__analyzerPool is not None:
                    self.__analyzerPool.close()
            finally:
                self.__accountStorage.terminate()
            raise

        print(termcolor.colored("   TRADEMANAGER Manager", 'light_blue'), termcolor.colored("Initialization Complete! --------------------------------------------------------------------------------------------------", 'green'))
    #Manager Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    
    
    #Manager Process Functions ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def start(self):
        try:
            #[1]: Get currency info from DATAMANGER
            self.__currencies.update(self.ipcA.getPRD(processName = 'DATAMANAGER', prdAddress = 'CURRENCIES'))

            #[2]: Currency Analyses Update
            cas = self.__currencyAnalyses
            for symbol, currency in self.__currencies.items():
                status = None if currency['info_server'] is None else currency['info_server']['status']
                cas.onCurrencyStatusUpdate(symbol = symbol, status = status)

            #[4]: Start Process Loop
            while self.__processLoopContinue:
                #[4-1]: Process any existing FAR and FARRs
                self.ipcA.processFARs()
                self.ipcA.processFARRs()
                self.__analyzerControl.process()

                #[4-2]: Virtual Server Processing
                self.__virtualServer.process()

                #[4-3]: Accounts Processing
                self.__accounts.process()

                #[4-4]: Updates Processing
                self.process_TradeConfigurationUpdates()
                self.process_CurrencyAnalysisConfigurationUpdates()
                self.process_CurrencyAnalysisUpdates()
                self.__processDiagnosticStatus()

                #[4-5]: Loop Sleep
                time.sleep(0.001)
        finally:
            #[5]: Flush queued account writes before the manager IPC terminates.
            try:
                if self.__analyzerPool is not None:
                    self.__analyzerPool.close()
            finally:
                self.__accountStorage.terminate()

    def process_TradeConfigurationUpdates(self):
        accounts = self.__accounts
        for update in self.__tradeConfigurations.getUpdates():
            uType  = update['type']
            tcCode = update['code']
            if uType == 'NEW':
                accounts.onTradeConfigurationAdd(tradeConfigurationCode = tcCode)

    def process_CurrencyAnalysisConfigurationUpdates(self):
        cas = self.__currencyAnalyses
        for update in self.__currencyAnalysisConfigurations.getUpdates():
            uType   = update['type']
            cacCode = update['code']
            if uType == 'NEW':
                cas.onNewCurrencyAnalysisConfiguration(cacCode = cacCode)

    def process_CurrencyAnalysisUpdates(self):
        accounts = self.__accounts
        for update in self.__currencyAnalyses.getUpdates():
            uType  = update['type']
            caCode = update['code']
            if uType == 'NEW':
                accounts.onCurrencyAnalysisAdd(currencyAnalysisCode = caCode)

    def terminate(self, requester):
        self.__processLoopContinue = False
    #Manager Process Functions END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Manager Internal Functions ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #---Process Configuration
    def __readTradeManagerConfig(self):
        #[1]: Configuration File Read
        try:
            config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'tmConfig.config')
            with open(config_dir, 'r') as f:
                config_loaded = json.load(f)
        except: 
            config_loaded = dict()

        #[2]: Contents Verification
        #---[2-1]: Print_Update
        print_update = config_loaded.get('print_Update', True)
        if not isinstance(print_update, bool): print_update = True
        #---[2-2]: Print_Warning
        print_warning = config_loaded.get('print_Warning', True)
        if not isinstance(print_warning, bool): print_warning = True
        #---[2-3]: Print_Error
        print_error = config_loaded.get('print_Error', True)
        if not isinstance(print_error, bool): print_error = True

        #[3]: Update and save the configuration
        self.__config_TradeManager = {'print_Update':  print_update,
                                      'print_Warning': print_warning,
                                      'print_Error':   print_error}
        self.__saveTradeManagerConfig()
    
    def __saveTradeManagerConfig(self):
        #[1]: Reformat config for save
        config = self.__config_TradeManager
        config_toSave = {'print_Update':  config['print_Update'],
                         'print_Warning': config['print_Warning'],
                         'print_Error':   config['print_Error']}

        #[2]: Save the reformatted configuration file
        config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'tmConfig.config')
        try:
            with open(config_dir, 'w') as f:
                json.dump(config_toSave, f, indent=4)
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting to Save Trade Manager Configuration. User Attention Strongly Advised"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}\n"),
                          logType = 'Error', 
                          color   = 'light_red')

    #---System
    def __logger(self, message, logType, color):
        if (self.__config_TradeManager[f'print_{logType}'] == True): 
            _time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
            print(termcolor.colored(f"[TRADEMANAGER-{_time_str}] {message}", color))
    #Manager Internal Functions END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #FAR Handlers -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __registerAnalyzerHandlers(self):
        self.ipcA.addFARHandler('setAnalyzerCount', self.__far_setAnalyzerCount, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('rebalanceAnalyzers', self.__far_rebalanceAnalyzers, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getAnalyzerStatus', self.__far_getAnalyzerStatus, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getLiveStatus', self.__far_getLiveStatus, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getLiveDiagnosticStatus', self.__far_getLiveDiagnosticStatus, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getLiveConfigurations', self.__far_getLiveConfigurations, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getPaperTestStatus', self.__far_getPaperTestStatus, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        self.ipcA.addFARHandler('getMeasurementPaperStatus', self.__far_getMeasurementPaperStatus, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

    def __analyzerRequesterAllowed(self, requester):
        return requester == 'MAIN' or self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',))

    def __far_getMeasurementPaperStatus(self, requester, requestID = None):
        if requester != 'live-gui/GUI' or not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'result': False, 'message': 'MEASUREMENT_PAPER_GUARD_REJECTED'}
        result = self.__accounts.getMeasurementPaperStatus()
        if result.get('result') is not True:
            return result
        analyses = self.__currencyAnalyses.getPaperTestStatus(symbols = ['XRPUSDT', 'RKLBUSDT'], measurement = True)
        result['analysis'] = [{key: row.get(key) for key in (
            'code', 'symbol', 'configurationCode', 'status', 'chronologicalStatus',
            'lastReceived', 'generalIndicatorCount', 'generalIndicatorsReady')}
            for row in analyses if row.get('code') in ('PAPER_XRPUSDT', 'MEASUREMENT_RKLB_ANALYSIS')]
        result['tradeConfigurations'] = {code: self.__tradeConfigurations.getConfiguration(code)
            for code in ('PAPER04_MEASUREMENT_XRP', 'PAPER04_MEASUREMENT_RKLB')}
        row = next((row for row in analyses if row.get('code') == 'MEASUREMENT_RKLB_ANALYSIS'), None)
        collecting = self.__currencies.get('RKLBUSDT', {}).get('collecting')
        known = isinstance(collecting, (list, tuple)) and len(collecting) == 2 and all(type(v) is bool for v in collecting)
        result['marketPreparation'] = {
            'configuration': self.__currencyAnalysisConfigurations.getConfiguration('SMA20'),
            'analysis': None if row is None else {key: row.get(key) for key in ('code', 'symbol', 'configurationCode', 'status')} | {
                'ready': row.get('chronologicalStatus') == 'current' and row.get('generalIndicatorCount', 0) > 0 and
                    row.get('generalIndicatorsReady') == row.get('generalIndicatorCount')},
            'collecting': list(collecting) if known else None}
        return result

    def __far_setAnalyzerCount(self, requester, requestID = None, nAnalyzers = None):
        if not self.__analyzerRequesterAllowed(requester):
            return {'result': False, 'message': 'Invalid requester'}
        return self.__analyzerControl.setCount(nAnalyzers)

    def __far_rebalanceAnalyzers(self, requester, requestID = None):
        if not self.__analyzerRequesterAllowed(requester):
            return {'result': False, 'message': 'Invalid requester'}
        return self.__analyzerControl.rebalance()

    def __far_getAnalyzerStatus(self, requester, requestID = None):
        if not self.__analyzerRequesterAllowed(requester):
            return {'result': False, 'message': 'Invalid requester'}
        return {'result': True, **self.__analyzerControl.status()}

    def __far_getPaperTestStatus(self, requester, requestID = None, code = None, symbols = None, allowMixedReadOnly = False):
        """Bounded, read-only evidence for the explicitly named paper test."""
        rejected = {'result': False, 'message': 'PAPER_TEST_STATUS_REJECTED'}
        if type(allowMixedReadOnly) is not bool:
            return rejected
        if requester != 'live-gui/GUI' or not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return rejected
        if code is not None and code not in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'):
            return rejected
        if symbols is not None and (not isinstance(symbols, (list, tuple)) or len(symbols) > 50 or
                any(type(symbol) is not str or not 0 < len(symbol) <= 64 or
                    not symbol.isascii() or not symbol.isalnum() or not symbol.isupper() or
                    not symbol.endswith('USDT') for symbol in symbols) or len(set(symbols)) != len(symbols)):
            return rejected
        accounts = self.__accounts.getPaperTestStatus(code = code, symbols = symbols, allowMixedReadOnly = allowMixedReadOnly)
        if accounts.get('result') is not True:
            return rejected
        analyses = self.__currencyAnalyses.getPaperTestStatus(symbols = symbols)
        analyses = [item for item in analyses if isinstance(item, dict) and
                    isinstance(item.get('code'), str) and item['code'].startswith('PAPER_')]
        configurations = []
        allowedCodes = {f'PAPER_A{index:02d}' for index in range(1, 51)}
        for name in self.__currencyAnalysisConfigurations.getCodes():
            if name not in allowedCodes:
                continue
            configuration = self.__currencyAnalysisConfigurations.getConfiguration(name)
            configurations.append({'code': name,
                                   'intervalIDs': sorted(key for key in configuration if type(key) is int),
                                   'nIntervals': len(configuration)})
        return {'result': True, 'sampleEpochSeconds': time.time(),
                'accounts': accounts, 'analysis': analyses,
                'analysisConfigurations': configurations,
                'tradeConfigurations': [{'code': name} for name in ('PAPER_T01', 'PAPER_T02', 'PAPER_T03')
                                        if self.__tradeConfigurations.exists(name)]}

    def __far_getLiveConfigurations(self, requester, requestID = None, kind = None, code = None):
        if requester != 'MAIN' or kind not in ('analysis', 'trade') or (code is not None and not isinstance(code, str)):
            return {'result': False}
        configurations = self.__currencyAnalysisConfigurations if kind == 'analysis' else self.__tradeConfigurations
        items = []
        for name in configurations.getCodes():
            if code is not None and name != code:
                continue
            item = {'code': name, 'kind': kind}
            if code is not None:
                configuration = configurations.getConfiguration(name)
                if kind == 'analysis':
                    item['intervalIDs'] = sorted(key for key in configuration if type(key) is int)
                    item['nIntervals'] = len(configuration)
                else:
                    for field in ('leverage', 'isolated', 'orderType', 'orderOffset', 'direction',
                                  'fullStopLossImmediate', 'fullStopLossClose', 'postStopLossReentry', 'teff_functionType', 'strategyType'):
                        value = configuration.get(field)
                        if type(value) in (str, bool, int, float):
                            item[field] = value
            items.append(item)
        return {'result': True, 'items': items}

    def __far_getLiveStatus(self, requester, requestID = None, section = None, code = None):
        if requester != 'MAIN':
            return {'result': False, 'message': 'Invalid requester'}
        if section not in ('analysis', 'market', 'account', 'collection'):
            return {'result': False, 'message': 'section must be analysis, market or account'}
        if code is not None and not isinstance(code, str):
            return {'result': False, 'message': 'code must be a string or None'}
        if section == 'analysis':
            items = self.__currencyAnalyses.getStatus(code)
        elif section == 'account':
            items = self.__accounts.getStatus(code)
        elif section == 'collection':
            items = []
            for symbol, currency in self.__currencies.items():
                if code is not None and symbol != code:
                    continue
                collecting = currency.get('collecting')
                known = isinstance(collecting, (tuple, list)) and len(collecting) == 2 and all(type(value) is bool for value in collecting)
                items.append({'symbol': symbol, 'collectingStream': collecting[0] if known else None,
                              'collectingHistorical': collecting[1] if known else None})
        else:
            items = [{'symbol': symbol,
                      'status': currency['info_server']['status'] if currency.get('info_server') is not None else None}
                     for symbol, currency in self.__currencies.items() if code is None or symbol == code]
        return {'result': True, 'items': items}

    def __far_getLiveDiagnosticStatus(self, requester, requestID = None, analysisCode = None, accountCode = None, symbols = None):
        """General read-only status; existing GUI permissions are unchanged."""
        if requester != 'MAIN':
            return {'result': False, 'message': 'Invalid requester'}
        if any(code is not None and not isinstance(code, str) for code in (analysisCode, accountCode)):
            return {'result': False, 'message': 'analysisCode/accountCode must be a string or None'}
        if symbols is not None and (not isinstance(symbols, (tuple, list)) or len(symbols) > 50
                or any(not isinstance(symbol, str) or not 0 < len(symbol) <= 64 for symbol in symbols)):
            return {'result': False, 'message': 'Invalid symbols'}
        return {'result': True, 'sampleEpochSeconds': time.time(),
                'accounts': self.__accounts.getDiagnosticStatus(code = accountCode, symbols = symbols),
                'analysis': self.__currencyAnalyses.getDiagnosticStatus(symbols = symbols, code = analysisCode,
                                                                         strategyInputs = self.__diagnosticStrategyInputs())}

    def __diagnosticStrategyInputs(self):
        inputs = {}
        for code in self.__tradeConfigurations.getCodes():
            configuration = self.__tradeConfigurations.getConfiguration(code)
            if not isinstance(configuration, dict):
                continue
            strategy = configuration.get('strategyType', 'tef')
            name = configuration.get('teff_functionType') if strategy == 'tef' else strategy
            if isinstance(name, str):
                inputs[name] = getDeclaredAnalysisInputs(configuration)
        return inputs

    def __processDiagnosticStatus(self):
        """Keep sanitized snapshots independent of monitor RPCs and trading work."""
        try:
            if not diagnostics.enabled():
                return
            now = time.monotonic()
            if now < getattr(self, '_TradeManager__diagnosticStatusDue', 0):
                return
            self.__diagnosticStatusDue = now + 30
            analyses = []
            for row in self.__currencyAnalyses.getDiagnosticStatus(strategyInputs = self.__diagnosticStrategyInputs()):
                item = {key: row.get(key) for key in (
                    'code', 'symbol', 'status', 'analyzer', 'lastReceived', 'received_ns',
                    'chronologicalStatus', 'latestOutputTimestamp', 'generalIndicatorCount',
                    'generalIndicatorsReady', 'missingGeneralIndicators', 'nnaReady', 'nnaInputStatus',
                    'nnaOutputStatus', 'strategyInputsReady', 'strategyInputsStatus')}
                missingGeneral = row.get('missingGeneralIndicators') or []
                item['missingGeneralIndicators'] = missingGeneral[:64]
                item['missingGeneralIndicatorCount'] = len(missingGeneral)
                missingNNA = [value['key'] for value in row['nna'] if value['value'] is None]
                item['nnaMissingKeys'] = missingNNA[:64]
                item['nnaMissingCount'] = len(missingNNA)
                item['nnaStatus'] = [{key: value[key] for key in ('key', 'inputStatus', 'outputStatus', 'modelStatus')}
                                     for value in row['nna'][:64]]
                item['nnaStatusOmitted'] = max(0, len(row['nna']) - 64)
                strategyReadiness = row.get('strategyInputsReady') or {}
                item['strategyInputsReady'] = dict(islice(strategyReadiness.items(), 64))
                item['strategyInputsOmitted'] = max(0, len(strategyReadiness) - 64)
                timing = row.get('timing') or {}
                item['generation_ms'] = timing.get('generation_ms')
                item['dispatchToTradeManager_ms'] = timing.get('dispatchToTradeManager_ms')
                analyses.append(item)
                trace = diagnostics.trace_id(row['symbol'], 0, row['code'])
                if row['chronologicalStatus'] == 'stale':
                    diagnostics.incident('analysis_stale', trace = trace, symbol = row['symbol'], code = row['code'])
                elif row['chronologicalStatus'] == 'current':
                    diagnostics.recover('analysis_stale', trace = trace, symbol = row['symbol'], code = row['code'])
            accounts = self.__accounts.getDiagnosticStatus(periodic = True).get('accounts', [])
            observedUtc = time.time()
            snapshot = diagnostics.trace_id('status', time.monotonic_ns())
            for name, rows in (('analyses', analyses), ('accounts', accounts)):
                batches = max(1, (len(rows) + 49)//50)
                if not rows:
                    diagnostics.status(name, [], snapshot = snapshot, totalRows = 0, observedUtc = observedUtc)
                for start in range(0, len(rows), 50):
                    diagnostics.status(name, rows[start:start + 50], snapshot = snapshot,
                                       batch = start//50, batches = batches, totalRows = len(rows), observedUtc = observedUtc)
        except Exception as error:
            # A failed observer must never interrupt account/market processing.
            try:
                diagnostics.observe('status_errors', stage = 'trade_manager', reason = type(error).__name__)
            except Exception:
                pass

    #<DATAMANAGER>
    def __far_onCurrenciesUpdate(self, requester, updatedContents):
        #[1]: Source Check
        if requester != 'DATAMANAGER':
            return

        #[2]: Instances
        currencies  = self.__currencies
        cas         = self.__currencyAnalyses
        accounts    = self.__accounts
        vs          = self.__virtualServer
        func_getPRD = self.ipcA.getPRD

        #[3]: Updates Read 
        for uContent in updatedContents:
            symbol    = uContent['symbol']
            contentID = uContent['id']
            #[3-1]: Currency Dict Update
            currency = func_getPRD(processName = 'DATAMANAGER', prdAddress = ('CURRENCIES', symbol))
            currencies[symbol] = currency

            #[3-2]: Status Update Check
            statusUpdated = False
            if contentID == '_ADDED':
                accounts.onNewCurrency(symbol = symbol)
                vs.onNewCurrency(symbol       = symbol)
                statusUpdated = True
            else:
                if contentID[0] == 'info_server':
                    try:    contentID_1 = contentID[1]
                    except: contentID_1 = None
                    if   contentID_1 is None:     statusUpdated = True
                    elif contentID_1 == 'status': statusUpdated = True

            #[3-3]: Status Update Response
            if statusUpdated:
                status = None if currency['info_server'] is None else currency['info_server']['status']
                cas.onCurrencyStatusUpdate(symbol = symbol, status = status)

    #<GUI>
    def __far_updateConfiguration(self, requester, requestID, newConfiguration):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return
        
        #[2]: Configuration Update
        tmConfig = self.__config_TradeManager
        tmConfig['print_Update']  = newConfiguration['print_Update']
        tmConfig['print_Warning'] = newConfiguration['print_Warning']
        tmConfig['print_Error']   = newConfiguration['print_Error']
        self.__saveTradeManagerConfig()

        #[3]: Announcement
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CONFIGURATION', prdContent = self.__config_TradeManager)

        #[4]: Result Return
        return {'result':        True, 
                'message':       "Configuration Successfully Updated!", 
                'configuration': self.__config_TradeManager}
    
    #<BINANCEAPI>
    def __far_onKlineStreamReceival(self, requester, symbol, kline):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        
        #[2]: Record the last close price
        self.__currencies_lastKline[symbol] = kline

        #[3]: Virtual Server & Accounts Response
        self.__virtualServer.onKlineStreamReceival(symbol = symbol, kline = kline)
        self.__accounts.onKlineStreamReceival(symbol      = symbol, kline = kline)

    def __far_onDepthStreamReceival(self, requester, symbol, depth):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return

        #[2]: Virtual Server & Accounts Response
        self.__virtualServer.onDepthStreamReceival(symbol = symbol, depth = depth)
    #FAR Handlers END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
