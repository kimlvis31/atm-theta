#ATM Modules
import ipc
import constants
from research.core.managers.workers.trade_manager.trade_configurations             import TradeConfigurations
from research.core.managers.workers.trade_manager.currency_analysis_configurations import CurrencyAnalysisConfigurations
from research.core.managers.research_jobs import ResearchJobs

#Python Modules
import time
import termcolor
import json
import os
import traceback
from datetime import datetime

#Constants
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

class TradeManager:
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, ipcA):
        print(termcolor.colored("   Initializing", 'green'), termcolor.colored("TRADEMANAGER Manager", 'light_blue'), termcolor.colored("--------------------------------------------------------------------------------------------------------------", 'green'))
        
        #[1]: System
        self.path_project = path_project
        self.ipcA         = ipcA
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

        #[5]: Training jobs are composited here; no separate manager process.
        self.__researchJobs = ResearchJobs(path_project, ipcA)

        #[6]: Configuration control
        self.ipcA.addFARHandler('updateConfiguration', self.__far_updateConfiguration, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

        #[8]: Process Control
        self.__processLoopContinue = True

        print(termcolor.colored("   TRADEMANAGER Manager", 'light_blue'), termcolor.colored("Initialization Complete! --------------------------------------------------------------------------------------------------", 'green'))
    #Manager Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    
    
    #Manager Process Functions ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def start(self):
        self.__researchJobs.start()
        try:
            while self.__processLoopContinue:
                self.ipcA.processFARs()
                self.ipcA.processFARRs()
                self.__tradeConfigurations.getUpdates()
                self.__currencyAnalysisConfigurations.getUpdates()
                time.sleep(0.001)
        finally:
            self.__researchJobs.terminate()

    def terminate(self, requester):
        self.__processLoopContinue = False

    #Manager Process Functions END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Manager Internal Functions ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #---Process Configuration
    def __readTradeManagerConfig(self):
        #[1]: Configuration File Read
        try:
            config_dir = os.path.join(self.path_project, 'sys', 'configs', 'research', 'core', 'tmConfig.config')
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
        config_dir = os.path.join(self.path_project, 'sys', 'configs', 'research', 'core', 'tmConfig.config')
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
    #<GUI>
    def __far_updateConfiguration(self, requester, requestID, newConfiguration):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('research-gui',)):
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
