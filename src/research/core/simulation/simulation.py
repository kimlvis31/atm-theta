"""Research simulation lifecycle, data preparation and analysis orchestration."""
from .gpu_replay import Simulation as SimulationGPUReplay
from .account import Simulation as SimulationAccount
from .orders import Simulation as SimulationOrders
from .execution import Simulation as SimulationExecution
from .reporting import Simulation as SimulationReporting
from .state_diagnostics import Simulation as SimulationStateDiagnostics

#ATM Modules
from common.comm import ipc
from common.market_analysis import analyzers
from common.market_analysis.analysis_order import validateAnalysisModel, CombinedAnalysis, getHistoryTimestamp
from common.market_data import aggregators
import auxiliaries
from common.trade_core import trade_control_tracker
import constants
from common.trade_strat import strategy
from common.neural_networks.model_store import loadInferenceData

#Python Modules
import time
import termcolor
import json
import os
import traceback
import numpy
from collections import deque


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
_FETCHCHUNKSIZE    = 1440
_PROCESSTIMEOUT_NS = 100e6


class Simulation(SimulationGPUReplay, SimulationAccount, SimulationOrders, SimulationExecution, SimulationReporting, SimulationStateDiagnostics):
    from research.core.simulation.job_diagnostics import JobDiagnostics as __JobDiagnostics, job_stage as __jobStage
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, simulatorIndex, ipcA, simulationCode, simulationRange, considerSlippage, assets, positions, currencyAnalysisConfigurations, tradeConfigurations, creationTime, device = "CPU", precision = None, analysisExport = None, partialLimitFills = False, inferencePrecision = None, enginePrecision = None, analysisPrecision = None, strategyParameterPrecision = None, gpuChunkDays = 30, gpuWorkload = None):
        #[1]: Instances
        self.__device = str(device).upper()
        if self.__device not in ("CPU", "GPU"):
            raise ValueError("Simulation device must be CPU or GPU")
        if self.__device == 'GPU':
            if type(gpuChunkDays) is not int or not 1 <= gpuChunkDays <= 30:
                raise ValueError('gpuChunkDays must be an integer from 1 to 30')
            self.__gpuChunkDays = gpuChunkDays
        self.__precision = precision
        from .inference_precision import resolve_inference_precision
        self.__inferencePrecision = resolve_inference_precision(inferencePrecision)
        if self.__device=='CPU' and self.__inferencePrecision==8:
            raise ValueError('CPU FP8 inference is unavailable; choose FP16 or FP32')
        if self.__device == 'GPU':
            from .gpu.precision import resolve_precision_groups,announce_precision_adjustments
            groups=resolve_precision_groups('simulation',precision,engine_precision=enginePrecision,
                analysis_precision=analysisPrecision,strategy_parameter_precision=strategyParameterPrecision,inference_precision=self.__inferencePrecision)
            announce_precision_adjustments(groups)
            self.__precision,self.__analysisPrecision,self.__inferencePrecision=groups.engine,groups.analysis,groups.inference
            self.__strategyParameterPrecision=groups.strategy_parameter
            self.__precisionGroups=groups
        elif enginePrecision is not None or analysisPrecision is not None or strategyParameterPrecision is not None:
            raise ValueError('CPU simulation retains its existing engine and indicator precision')
        self.__gpuReplay = None
        self.path_project   = path_project
        self.simulatorIndex = simulatorIndex
        self.ipcA           = ipcA

        #[2]: Simulation Variables
        #---[2-1]: Defining Parameters
        self.__simulationCode                 = simulationCode
        self.__simulationRange                = (auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL, timestamp = simulationRange[0], nTicks = 0),
                                                 auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL, timestamp = simulationRange[1], nTicks = 1)-1)
        self.__considerSlippage               = considerSlippage
        if type(partialLimitFills) is not bool:
            raise ValueError('partialLimitFills must be a boolean')
        if gpuWorkload is not None and self.__device != 'GPU':
            raise ValueError('gpuWorkload applies only to GPU simulation')
        if self.__device == 'GPU':
            from .gpu.precision import resolve_workload
            self.__gpuWorkload = resolve_workload(gpuWorkload,chunk_bars=gpuChunkDays*1440)
        self.__partialLimitFills = partialLimitFills
        self.__partialLimitUsed = {}
        self.__assets_def                     = assets
        self.__positions_def                  = positions
        self.__currencyAnalysisConfigurations = currencyAnalysisConfigurations
        self.__tradeConfigurations            = tradeConfigurations
        if self.__device == 'CPU' and any('gpuInputs' in tc for tc in tradeConfigurations.values()):
            raise ValueError('gpuInputs applies only to an explicit GPU simulation')
        self.__creationTime                   = creationTime

        #---[2-2]: Simulation Control
        self.__assets    = None
        self.__positions = None
        self.__orders    = dict()

        #---[2-3]: Data Control
        self.__data_raw            = dict()
        self.__data_agg            = dict()
        self.__data_timestamps     = dict()
        self.__data_nextFetchPoint = None
        self.__data_fetchRIDs      = dict()
        self.__data_fetchGroups    = dict()
        self.__marketSharedSlots   = None
        self.__marketTransportClosed = False
        self.__data_lastPrepared   = None
        self.__aggregators         = {'kline':    aggregators.aggregator_kline,
                                      'depth':    aggregators.aggregator_depth,
                                      'aggTrade': aggregators.aggregator_aggTrade,
                                      'metric':   aggregators.aggregator_metric}
        self.__lastClosedAggregations            = dict()
        self.__lastClosedAggregations_timestamps = dict()

        #---[2-4]: Analysis Control
        self.__analyzers           = None
        self.__analysisKwargs      = None
        self.__neuralNetworks      = dict()
        self.__neuralNetworkInputCaches = {}

        #---[2-5]: Simulation Results
        self.__tradeLogs         = list()
        self.__periodicReports   = dict()
        self.__simulationSummary = None
        self.__stateDiagnosticConsumer = None

        #---[2-6]: State Control
        self.__status             = 'QUEUED'
        self.__procStatus         = None
        self.__completion         = None
        self.__nextAnalysisTarget = None
        self.__lastAnalysisTarget = auxiliaries.getNextIntervalTickTimestamp(intervalID = KLINTERVAL, timestamp = simulationRange[1], nTicks = 0)
        self.__errorMsg           = None

    @__jobStage('simulation_setup', device_attr='_Simulation__device')
    def start(self):
        self.__diagnosticJob = self.__JobDiagnostics('simulation', self.__device)
        if self.__device == 'GPU':
            try:
                from .gpu.precision import require_precision
                self.__precision = require_precision('simulation', self.__precision)
                from .gpu.strategy_registry import load_registry
                from .gpu.strategy_precision import require_strategy_precision
                registry = load_registry(self.path_project)
                active_configurations = {definition['tradeConfigurationCode'] for definition in self.__positions_def.values()}
                for code in active_configurations:
                    configuration = self.__tradeConfigurations[code]
                    name = configuration.get('strategyType', 'tef')
                    if name == 'tef':
                        name = configuration['teff_functionType']
                    require_strategy_precision(registry.resolve(name).build(self.path_project), self.__precision)
            except Exception as error:
                self.__raiseSimulationError(errorCause='GPU_PRECISION_ERROR: ' + str(error))
                return
        #[1]: Analysis Parameters & Analysis To Process Sorted
        cacs = {code: dict(config) for code, config in self.__currencyAnalysisConfigurations.items()}
        combinedConfigurations = {code: config.pop('combined', {}) for code, config in cacs.items()}
        self.__combinedEngines = {}
        self.__combinedLinearized = {}
        self.__neuralNetworkInputCaches = {}
        func_ccapfcac = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration
        func_filrts   = auxiliaries.formatInvalidLinesReportToString
        aGenOrder     = analyzers.ANALYSIS_GENERATIONORDER
        simAnalyzers  = dict()
        invalidFound = False
        emptyConfigs = set()
        for cacCode, cac_all in cacs.items():
            aParams_all    = dict()
            atp_sorted_all = dict()
            for iID, cac_iID in cac_all.items():
                aParams_iID, invalidLines = func_ccapfcac(currencyAnalysisConfiguration = cac_iID)
                if invalidLines:
                    invalidFound = True
                    invalidLines_str = func_filrts(invalidLines = invalidLines)
                    print(termcolor.colored((f"[SIMULATOR{self.simulatorIndex}] Invalid Lines Detected In Interval '{iID}' While Attempting To Add Currency Analysis '{cacCode}'."+invalidLines_str), 'light_red'))
                elif aParams_iID or combinedConfigurations[cacCode]:
                    atp_sorted_iID = []
                    for aType in aGenOrder: 
                        atp_sorted_iID.extend([(aType, aCode) for aCode in aParams_iID if aCode.startswith(aType)])
                    aParams_all[iID]    = aParams_iID
                    atp_sorted_all[iID] = atp_sorted_iID
                else:
                    emptyConfigs.add((cacCode, iID))
            if aParams_all or combinedConfigurations[cacCode]:
                simAnalyzers[cacCode] = {'analysisParams':           aParams_all,
                                         'analysisToProcess_sorted': atp_sorted_all}
        if invalidFound:
            self.__raiseSimulationError(errorCause = 'INVALIDCURRENCYANALYSISCONFIGURATION')
            return
        for cacCode_empty, iID_empty in emptyConfigs:
            del cacs[cacCode_empty][iID_empty]
            if not cacs[cacCode_empty]:
                del cacs[cacCode_empty]
        self.__analyzers = simAnalyzers

        #[2]: Data Containers
        dRaw = self.__data_raw
        dAgg = self.__data_agg
        dTSs = self.__data_timestamps
        lcas = self.__lastClosedAggregations
        lTSs = self.__lastClosedAggregations_timestamps
        for symbol, position_def in self.__positions_def.items():
            cacCode = position_def['currencyAnalysisConfigurationCode']
            dRaw[symbol] = {target: dict() for target in ('kline', 'depth', 'aggTrade', 'metric')}
            dAgg[symbol] = dict()
            dTSs[symbol] = {'raw': {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')} if self.__device == 'CPU' else dict()}
            lcas[symbol] = dict()
            lTSs[symbol] = dict()
            dAgg_symbol = dAgg[symbol]
            dTSs_symbol = dTSs[symbol]
            lcas_symbol = lcas[symbol]
            lTSs_symbol = lTSs[symbol]
            for iID, aParams_iID in simAnalyzers[cacCode]['analysisParams'].items():
                dAgg_symbol[iID] = {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}
                dTSs_symbol[iID] = {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}
                lcas_symbol[iID] = {target: dict()  for target in ('kline', 'depth', 'aggTrade', 'metric')}
                lTSs_symbol[iID] = {target: deque() for target in ('kline', 'depth', 'aggTrade', 'metric')}
                dAgg_symbol_iID = dAgg_symbol[iID]
                dTSs_symbol_iID = dTSs_symbol[iID]
                for aCode in aParams_iID:
                    dAgg_symbol_iID[aCode] = dict()
                    dTSs_symbol_iID[aCode] = deque()

        #[3]: Analysis Keyword Arguments Construction
        aKwargs = dict()
        for symbol, position_def in self.__positions_def.items():
            precisions     = position_def['precisions']
            aParams        = simAnalyzers[position_def['currencyAnalysisConfigurationCode']]['analysisParams']
            dAgg_symbol    = dAgg[symbol]
            aKwargs_symbol = dict()
            for iID in aParams:
                dAgg_symbol_iID = dAgg_symbol[iID]
                aKwargs_symbol[iID] = {'intervalID':     iID,
                                       'precisions':     precisions,
                                       'klines':         dAgg_symbol_iID['kline'],
                                       'depths':         dAgg_symbol_iID['depth'],
                                       'aggTrades':      dAgg_symbol_iID['aggTrade'],
                                       'metrics':        dAgg_symbol_iID['metric'],
                                       'neuralNetworks': self.__neuralNetworks}
            aKwargs[symbol] = aKwargs_symbol
        self.__analysisKwargs = aKwargs
        
        #[4]: Format Assets
        sc_assets = dict()
        for assetName, asset in self.__assets_def.items():
            iwb = asset['initialWalletBalance']
            sc_assets[assetName] = {'marginBalance':                 iwb,
                                    'walletBalance':                 iwb,
                                    'isolatedWalletBalance':         0,
                                    'isolatedPositionInitialMargin': 0,
                                    'crossWalletBalance':            iwb,
                                    'openOrderInitialMargin':        0,
                                    'crossPositionInitialMargin':    0,
                                    'crossMaintenanceMargin':        0, 
                                    'unrealizedPNL':                 0,
                                    'isolatedUnrealizedPNL':         0,
                                    'crossUnrealizedPNL':            0,
                                    'availableBalance':              iwb,
                                    #Positional Distribution
                                    'allocatableBalance': 0,
                                    'allocatedBalance':   0,
                                    #Risk Management
                                    'commitmentRate': None,
                                    'riskLevel':      None,
                                    #Result Summary Computation
                                    'WBTA': {'count':                0,
                                             'sum_x':                0,
                                             'sum_xx':               0,
                                             'sum_y':                0,
                                             'sum_yy':               0,
                                             'sum_xy':               0,
                                             'initialWalletBalance': iwb,
                                             'minimumWalletBalance': iwb,
                                             'maximumWalletBalance': iwb,
                                             'finalWalletBalance':   iwb,
                                             'firstUpdatedTS':       None},
                                   }
        self.__assets = sc_assets

        #[5]: Format Positions
        sc_positions = dict()
        sRange       = self.__simulationRange
        func_gitct   = trade_control_tracker.getInitializedTradeControlTracker
        func_gnitt   = auxiliaries.getNextIntervalTickTimestamp
        for symbol, position_def in self.__positions_def.items():
            #[5-1]: Generation Range Determination
            drs_min = None
            drs_max = None
            for t in ('kline', 'depth', 'aggTrade', 'metric'):
                drs_t       = position_def['dataRanges'][t]
                drs_t_inSim = [dr for dr in drs_t if sRange[0] <= dr[1] and dr[0] <= sRange[1]] if drs_t else []
                if not drs_t_inSim:
                    continue
                drs_t_inSim_min = drs_t_inSim[0][0]
                drs_t_inSim_max = drs_t_inSim[-1][1]
                if drs_min is None or drs_t_inSim_min < drs_min: drs_min = drs_t_inSim_min
                if drs_max is None or drs_max < drs_t_inSim_max: drs_max = drs_t_inSim_max
            if drs_min is None or drs_max is None:
                gr = None
            else:
                gr = (func_gnitt(intervalID = KLINTERVAL, timestamp = max(drs_min, sRange[0]), nTicks = 0),
                      func_gnitt(intervalID = KLINTERVAL, timestamp = min(drs_max, sRange[1]), nTicks = 1)-1)
            #[5-2]: Position Data
            sc_position = {#Base
                           'quantity':                0,
                           'entryPrice':              None,
                           'isolatedWalletBalance':   0,
                           'positionInitialMargin':   0,
                           'openOrderInitialMargin':  0,
                           'maintenanceMargin':       0,
                           'currentPrice':            None,
                           'unrealizedPNL':           None,
                           'liquidationPrice':        None,
                           #Positional Distribution
                           'allocatedBalance': 0,
                           #Risk Management
                           'commitmentRate': None,
                           'riskLevel':      None,
                           #Variation Tracking
                           '_quantity_new':      0,
                           '_entryPrice_new':    None,
                           '_liquidationReport': None,
                           #Trade Control
                           'tradeControlTracker':   func_gitct(),
                           '_tradeHandlers':        deque(),
                           '_orderCreationRequest': None,
                           #Generation Range
                           'GR': gr
                          }
            sc_positions[symbol] = sc_position
        self.__positions = sc_positions

        #[6]: Status & Completion Update
        self.__updateStatus(status = 'PROCESSING')
        self.__updateCompletion(completion = 0)
        self.__procStatus = 'PROCESSING'
        
        #[7]: Neural Networks Connections Data Request
        nns = self.__neuralNetworks
        for analyzer in simAnalyzers.values():
            for parameters in analyzer['analysisParams'].values():
                for code, params in parameters.items():
                    if code.startswith('NNA'):
                        nns[params['nnCode']] = None
        for configuration in combinedConfigurations.values():
            for params in configuration.values():
                if params.get('analysisType') == 'NNA':
                    nns[params['nnCode']] = None
        versionTwoCodes = set()
        for nnCode in nns:
            try:
                modelData = loadInferenceData(self.path_project, nnCode)
                if modelData is None:
                    raise ValueError(f"Saved neural network '{nnCode}' was not found")
                validateAnalysisModel(modelData)
                if modelData['formatVersion'] == 2:
                    versionTwoCodes.add(nnCode)
                from .nna_inference import create_research_inference_model
                nns[nnCode] = create_research_inference_model(modelData,
                    device='cuda' if self.__device == 'GPU' else 'cpu',
                    precision=getattr(self,'_Simulation__inferencePrecision',32))
            except Exception as error:
                print(termcolor.colored(f'[SIMULATOR{self.simulatorIndex}] Unable to load neural-network analysis: {error}', 'light_red'))
                self.__raiseSimulationError(errorCause = 'NEURALNETWORKCONNECTIONLOADERROR')
                return

        try:
            for symbol, definition in self.__positions_def.items():
                code = definition['currencyAnalysisConfigurationCode']
                analyzer = simAnalyzers[code]
                configuration = combinedConfigurations[code]
                applied = {params['nnCode'] for values in analyzer['analysisParams'].values()
                           for name, params in values.items() if name.startswith('NNA')}
                if not configuration and not applied.intersection(versionTwoCodes):
                    continue
                engine = CombinedAnalysis(configuration, analyzer['analysisParams'], nns, analyzers.COMBINED_ANALYSES)
                self.__combinedEngines[symbol] = engine
                self.__combinedLinearized[symbol] = {}
        except Exception as error:
            print(termcolor.colored(f'[SIMULATOR{self.simulatorIndex}] Unable to prepare combined analysis: {error}', 'light_red'))
            self.__raiseSimulationError(errorCause = 'NEURALNETWORKCONNECTIONLOADERROR')
            return

        #[8]: Fetch Requests Dispatch & Analysis Target Set
        if self.__device == 'GPU':
            try:
                self.__initializeGPUReplay()
            except Exception as error:
                self.__raiseSimulationError(errorCause='GPU_REPLAY_ERROR: ' + str(error) + (' GPU memory is insufficient. Adjust gpuWorkload and run again; settings were not reduced automatically.' if type(error).__name__=='OutOfMemoryError' else ''))
                return
        self.__sendMarketDataFetchRequests()
        self.__nextAnalysisTarget = self.__simulationRange[0]

    #State Control --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def getStatus(self):
        return self.__status

    def closeMarketTransport(self):
        self.__marketTransportClosed = True
        slots = getattr(self, '_Simulation__marketSharedSlots', None)
        if slots is not None:
            slots.close()

    def getMarketTransportStats(self):
        slots = getattr(self, '_Simulation__marketSharedSlots', None)
        return slots.stats() if slots is not None else {}
    
    def setActivation(self, activation):
        if activation: status_new = 'PROCESSING'
        else:          status_new = 'PAUSED'
        self.__updateStatus(status = status_new)
    
    def isProcessing(self):
        #[1]: Status Check
        if self.__status != 'PROCESSING' or self.__procStatus != 'PROCESSING':
            return False
        
        #[2]: Processing Readiness Check
        lp       = self.__data_lastPrepared
        naTarget = self.__nextAnalysisTarget
        if lp is None or naTarget is None or not naTarget <= lp:
            return False

        #[3]: All Checks Passed, Return True
        return True

    def __raiseSimulationError(self, errorCause):
        self.__updateStatus(status = 'ERROR')
        self.__errorMsg = errorCause
        
    def __updateStatus(self, status):
        #[1]: New Status Check & Update
        if self.__status == status:
            return
        self.__status = status
        observation = getattr(self, '_Simulation__diagnosticJob', None)
        if observation is not None:
            if status in ('ERROR', 'COMPLETED'):
                observation.finish('failed' if status == 'ERROR' else 'completed')
            elif status == 'PAUSED':
                observation.transition('paused')
            elif status == 'PROCESSING':
                observation.transition('execute')
        if status in ('ERROR', 'COMPLETED'):
            self.closeMarketTransport()

        #[2]: New Status Announcement
        self.ipcA.sendFAR(targetProcess  = 'SIMULATIONMANAGER', 
                          functionID     = 'onSimulationUpdate', 
                          functionParams = {'simulationCode': self.__simulationCode, 
                                            'updateType':     'STATUS', 
                                            'updatedValue':   status}, 
                          farrHandler    = None)
        if status == 'COMPLETED':
            self.ipcA.sendFAR(targetProcess  = 'SIMULATIONMANAGER', 
                              functionID     = 'onSimulationCompletion', 
                              functionParams = {'simulationCode':    self.__simulationCode, 
                                                'simulationSummary': self.__simulationSummary},
                              farrHandler    = None)

    def __updateCompletion(self, completion):
        self.__completion = completion
        self.ipcA.sendFAR(targetProcess  = 'SIMULATIONMANAGER', 
                          functionID     = 'onSimulationUpdate', 
                          functionParams = {'simulationCode': self.__simulationCode, 
                                            'updateType':     'COMPLETION', 
                                            'updatedValue':   self.__completion}, 
                          farrHandler    = None)
    #State Control END ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    


    
    #IPCs -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __sendMarketDataFetchRequests(self):
        if getattr(self, '_Simulation__marketTransportClosed', False):
            return
        #[1]: Instance
        sRange        = self.__simulationRange
        positions_def = self.__positions_def
        nfp           = self.__data_nextFetchPoint
        dfRIDs        = self.__data_fetchRIDs
        dfGroups      = self.__data_fetchGroups
        func_gnitt   = auxiliaries.getNextIntervalTickTimestamp
        func_sendFAR = self.ipcA.sendFAR
        func_odfr    = self.__farr_onDataFetchResponse

        #[2]: Fetch Range Determination
        if self.__device == 'GPU' and self.__gpuStreaming:
            range_beg = sRange[0] if nfp is None else nfp
            range_end = min(range_beg + self.__getGPUWorkload()['chunkBars'] * 60 - 1, self.__lastAnalysisTarget - 1)
            self.__data_nextFetchPoint = range_end + 1 if range_end < self.__lastAnalysisTarget - 1 else None
        else:
            if nfp is None:
                range_beg = sRange[0]
                range_end = func_gnitt(intervalID = KLINTERVAL, timestamp = range_beg, nTicks = _FETCHCHUNKSIZE*2)-1
                nfp_new   = func_gnitt(intervalID = KLINTERVAL, timestamp = range_beg, nTicks = _FETCHCHUNKSIZE)
            else:
                range_beg = func_gnitt(intervalID = KLINTERVAL, timestamp = nfp,       nTicks = _FETCHCHUNKSIZE)
                range_end = func_gnitt(intervalID = KLINTERVAL, timestamp = range_beg, nTicks = _FETCHCHUNKSIZE)-1
                nfp_new   = range_beg
            if nfp_new <= sRange[1]:
                self.__data_nextFetchPoint = nfp_new
            else:
                self.__data_nextFetchPoint = None
            range_end = min(range_end, sRange[1])

        #[3]: Fetch Request Dispatch
        dfGroup_rIDs = set()
        for symbol, position_def in positions_def.items():
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                #[3-1]: Fetch Ranges Determination
                aRanges = position_def['dataRanges'][target]
                if not aRanges:
                    continue
                fRanges = []
                for aRange_beg, aRange_end in aRanges:
                    overlap_beg = max(range_beg, aRange_beg)
                    overlap_end = min(range_end, aRange_end)
                    if overlap_beg <= overlap_end:
                        fRanges.append((overlap_beg, overlap_end))

                #[3-2]: Fetch Requests Dispatch
                for fRange in fRanges:
                    array_input = self.__device == 'GPU' and self.__gpuStreaming
                    parameters = {'symbol': symbol, 'target': target, 'fetchRange': fRange}
                    shared = None
                    if array_input:
                        from research.core.market_data.shared_transport import SharedMarketSlots
                        if getattr(self, '_Simulation__marketSharedSlots', None) is None:
                            self.__marketSharedSlots = SharedMarketSlots()
                        if (KLINTERVAL == KLINE_INTERVAL_ID_1m and
                                all(type(value) is int and 0 <= value <= 2**32 - 1 for value in fRange)):
                            count = fRange[1] // 60 - fRange[0] // 60 + 1
                            columns = {'kline': 13, 'depth': 16, 'aggTrade': 10, 'metric': 7}[target]
                            shared = self.__marketSharedSlots.reserve(count, columns)
                            if shared is not None:
                                parameters['shared'] = shared
                    try:
                        rID = func_sendFAR(targetProcess = 'DATAMANAGER',
                                          functionID = 'fetchMarketDataArrays' if array_input else 'fetchMarketData',
                                          functionParams = parameters, farrHandler = func_odfr)
                    except Exception:
                        self.closeMarketTransport()
                        raise
                    dfRIDs[rID] = {'symbol':       symbol,
                                   'target':       target,
                                   'fetchGroupID': range_beg}
                    if shared is not None:
                        dfRIDs[rID].update(shared = shared, fetchRange = fRange)
                    dfGroup_rIDs.add(rID)

        #---[3-3]: Data Fetch Group Update
        dfGroups[range_beg] = {'fetchRange': (range_beg, range_end),
                               'rIDs':       dfGroup_rIDs,
                               'arrayInput': self.__device == 'GPU' and self.__gpuStreaming}

    def __farr_onDataFetchResponse(self, responder, requestID, functionResult):
        #[1]: Source Check
        if self.__status in ('ERROR', 'COMPLETED') or getattr(self, '_Simulation__marketTransportClosed', False):
            return
        if responder != 'DATAMANAGER':
            return
        
        #[2]: Instances
        dfRIDs   = self.__data_fetchRIDs
        dfGroups = self.__data_fetchGroups
        fReq = dfRIDs.get(requestID)
        if fReq is None:
            return
        fr_result     = functionResult['result']
        fr_data       = functionResult['data']
        fr_fetchRange = functionResult.get('fetchRange', None)

        #[3]: Result Check
        if fr_result != 'SDF':
            if self.__device == 'GPU':
                self.__releaseGPUInputs()
            self.__raiseSimulationError(errorCause = f'DATAFETCHERROR_{fr_result}')
            return

        #[4]: Request ID Check
        symbol = fReq['symbol']
        target = fReq['target']
        fgID   = fReq['fetchGroupID']

        #[5]: Data Record
        if dfGroups[fgID].get('arrayInput'):
            slots = getattr(self, '_Simulation__marketSharedSlots', None)
            if slots is not None:
                try:
                    fr_data = slots.receive(fReq.get('shared'), fr_data)
                except Exception as receive_error:
                    # A failed local read never consumes partial data. Retry
                    # this request through the existing queue path once.
                    if fReq.get('shared') is None:
                        self.__raiseSimulationError(errorCause = 'MARKETTRANSPORTERROR: ' + str(receive_error))
                        return
                    try:
                        retry = self.ipcA.sendFAR(targetProcess = 'DATAMANAGER', functionID = 'fetchMarketDataArrays',
                            functionParams = {'symbol': symbol, 'target': target, 'fetchRange': fReq['fetchRange']},
                            farrHandler = self.__farr_onDataFetchResponse)
                        dfRIDs[retry] = {key: fReq[key] for key in ('symbol', 'target', 'fetchGroupID')}
                        dfGroups[fgID]['rIDs'].remove(requestID)
                        dfGroups[fgID]['rIDs'].add(retry)
                        del dfRIDs[requestID]
                    except Exception as error:
                        self.__raiseSimulationError(errorCause = 'MARKETTRANSPORTERROR: ' + str(error))
                    return
            dfGroups[fgID].setdefault('arrays', {}).setdefault(symbol, {}).setdefault(target, []).append(fr_data)
        else:
            dRaw_symbol_target     = self.__data_raw[symbol][target]
            dTSs_symbol_raw_target = self.__data_timestamps[symbol]['raw'][target] if self.__device == 'CPU' else None
            dIdx_openTime = COMMONDATAINDEXES['openTime'][target]
            for dl in fr_data:
                dl_openTime = dl[dIdx_openTime]
                if dTSs_symbol_raw_target is not None and dl_openTime not in dRaw_symbol_target:
                    dTSs_symbol_raw_target.append(dl_openTime)
                dRaw_symbol_target[dl_openTime] = dl

        #[6]: Fetch Group Check
        del dfRIDs[requestID]
        dfGroups[fgID]['rIDs'].remove(requestID)

    def __farr_onSimulationDataSaveRequestResponse(self, responder, requestID, functionResult):
        #[1]: Source Check
        if responder != 'SIMULATIONMANAGER':
            return

        #[2]: Instances
        simCode    = functionResult['simulationCode']
        saveResult = functionResult['saveResult']
        errorMsg   = functionResult['errorMsg']

        #[3]: Result Handling
        if not saveResult:
            self.__raiseSimulationError(errorCause = errorMsg)
            return
        self.__updateStatus(status = 'COMPLETED')
    #IPCs END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


    #Simulation Process ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #---L1: Simulation Process Main
    def process(self):
        #[1]: Status Check
        status     = self.__status
        procStatus = self.__procStatus
        if not (status == 'PROCESSING' and procStatus == 'PROCESSING'): 
            return

        #[2]: Fetch Check & Aggregation
        dfGroups = self.__data_fetchGroups
        if dfGroups:
            dfgID_min  = min(dfGroups)
            dfg        = dfGroups[dfgID_min]
            dfg_fRange = dfg['fetchRange']
            dfg_rIDs   = dfg['rIDs']
            if not dfg_rIDs:
                try:
                    self.__prepareData(range_beg = dfg_fRange[0], range_end = dfg_fRange[1])
                except Exception as error:
                    if self.__device != 'GPU':
                        raise
                    self.__releaseGPUInputs()
                    self.__raiseSimulationError(errorCause='GPU_REPLAY_ERROR: ' + str(error) + (' GPU memory is insufficient. Adjust gpuWorkload and run again; settings were not reduced automatically.' if type(error).__name__=='OutOfMemoryError' else ''))
                    return
                del dfGroups[dfgID_min]

        if self.__device == "GPU":
            try:
                self.__processGPUReplay()
            except Exception as error:
                self.__releaseGPUInputs()
                self.__raiseSimulationError(errorCause='GPU_REPLAY_ERROR: ' + str(error) + (' GPU memory is insufficient. Adjust gpuWorkload and run again; settings were not reduced automatically.' if type(error).__name__=='OutOfMemoryError' else ''))
            return

        #[3]: Simulation Processing
        sRange  = self.__simulationRange
        nfPoint = self.__data_nextFetchPoint
        lp      = self.__data_lastPrepared
        if lp is None:
            return
        naTarget = self.__nextAnalysisTarget
        diagnosticFirstTarget = naTarget
        laTarget = self.__lastAnalysisTarget
        positions = self.__positions
        func_hkls   = self.__handleKlines
        func_pths   = self.__processTradeHandlers
        func_pts    = self.__processTrades
        func_uAcc   = self.__updateAccount
        func_rOrder = self.__removeOrder
        func_ga     = self.__generateAnalysis
        func_hars   = self.__handleAnalysisResults
        func_uwbta  = self.__updateWalletBalanceTrendAnalysis
        func_upr    = self.__updatePeriodicReport
        func_gnitt  = auxiliaries.getNextIntervalTickTimestamp
        stateDiagnostics = getattr(self, '_Simulation__stateDiagnosticConsumer', None)
        t_begin_ns   = time.perf_counter_ns()
        t_elapsed_ns = 0
        while naTarget <= lp and t_elapsed_ns < _PROCESSTIMEOUT_NS:
            #[3-1]: Perform Simulation
            #---[3-1-1]: Klines Handling & Trade Handlers Processing (OCR Generation)
            func_hkls(timestamp = naTarget)
            #---[3-1-2]: Trade Processing & Account Update
            updateAccount = True
            for symbol, position in positions.items():
                #[3-1-2-1]: Generation Range Check
                gr_symbol = position['GR']
                if gr_symbol is None or not (gr_symbol[0] <= naTarget <= gr_symbol[1]):
                    continue
                #[3-1-2-2]: Process Loop
                while True:
                    #[3-1-2-2-1]: Trade Handlers Processing (OCR & Order Generation)
                    func_pths(symbol = symbol, timestamp = naTarget)
                    #[3-1-2-2-2]: Trades Processing (OCR & Orders Processing) & Account Update
                    if not func_pts(symbol = symbol, timestamp = naTarget):
                        break
                    func_uAcc(timestamp = naTarget)
                    updateAccount = False
            if updateAccount:
                func_uAcc(timestamp = naTarget)
            #---[3-1-4]: OCR & Trade Handlers Clearing
            for symbol, position in positions.items():
                ocr = position['_orderCreationRequest']
                if ocr is not None and ocr['result'] is None and ocr.get('strategyID') in (None, 'tef'):
                    func_rOrder(orderCode = ocr['orderCode'])
                    position['_orderCreationRequest'] = None
                position['_tradeHandlers'].clear()

            if stateDiagnostics is not None:
                self.__recordCPUState(naTarget)
            
            #---[3-1-5]: Analysis Generation & Handling
            func_hars(timestamp = naTarget, linearizedAnalyses = func_ga(timestamp = naTarget))
            #---[3-1-6]: Wallet Balance Trend Analysis & Periodic Report Update
            func_uwbta(timestamp = naTarget)
            func_upr(timestamp   = naTarget)

            #[3-2]: Timer Update
            t_elapsed_ns = time.perf_counter_ns()-t_begin_ns

            #[3-3]: Fetch Requests Dispatch
            if naTarget == nfPoint:
                self.__sendMarketDataFetchRequests()
                nfPoint = self.__data_nextFetchPoint

            #[3-4]: Next Analysis Target & Completion Update
            naTarget = func_gnitt(intervalID = KLINTERVAL, timestamp = naTarget, nTicks = 1)

            #[3-5]: Completion Check
            if naTarget == laTarget:
                self.__saveGPUCompatibleResults()
                break
        self.__nextAnalysisTarget = naTarget
        observation = getattr(self, '_Simulation__diagnosticJob', None)
        if observation is not None:
            observation.interval('replay', t_elapsed_ns, int((naTarget-diagnosticFirstTarget)/KLINTERVAL_S))

        #[4]: Completion Update
        completion_new = round(((naTarget-1)-sRange[0]+1)/(sRange[1]-sRange[0]+1), 5)
        self.__updateCompletion(completion = completion_new)

    @__jobStage('simulation_data_prepare', device_attr='_Simulation__device')
    def __prepareData(self, range_beg, range_end):
        group = self.__data_fetchGroups.get(range_beg, {})
        if (self.__device == 'GPU' and group.get('arrayInput') and
                group.get('fetchRange') == (range_beg, range_end)):
            from .gpu.market_input import build_dense_raw
            self.__data_raw = build_dense_raw(self.__positions, range_beg, range_end,
                group.get('arrays', {}), legacy_raw=self.__data_raw)
            self.__data_lastPrepared = range_end
            self.__gpuPreparedEnd = range_end
            return
        #[1]: Instances
        positions     = self.__positions
        positions_def = self.__positions_def
        dRaw          = self.__data_raw
        dTSs          = self.__data_timestamps
        tTSs_raw   = auxiliaries.getTimestampList_byRange(intervalID = KLINTERVAL, timestamp_beg = range_beg, timestamp_end = range_end, lastTickInclusive = True)
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[2]: Dummy Filling
        for symbol in positions_def:
            #[2-1]: Instances
            dRaw_symbol     = dRaw[symbol]
            dTSs_symbol_raw = dTSs[symbol]['raw']
            gr_symbol       = positions[symbol]['GR']
            if gr_symbol is None:
                continue

            #[2-2]: Dummy Filling
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dRaw_symbol_target     = dRaw_symbol[target]
                dTSs_symbol_raw_target = dTSs_symbol_raw[target] if self.__device == 'CPU' else None
                for ts in tTSs_raw:
                    if ts in dRaw_symbol_target:
                        continue
                    if not (gr_symbol[0] <= ts <= gr_symbol[1]):
                        continue
                    ts_close = func_gnitt(intervalID = KLINTERVAL, timestamp = ts, nTicks = 1)-1
                    dRaw_symbol_target[ts] = (ts, ts_close)+DUMMYFRAMES[target]
                    if dTSs_symbol_raw_target is not None:
                        dTSs_symbol_raw_target.append(ts)
                if dTSs_symbol_raw_target is not None:
                    dTSs_symbol_raw[target] = deque(sorted(dTSs_symbol_raw_target))

        #[3]: Last Prepared Update
        self.__data_lastPrepared = range_end
        if self.__device == 'GPU' and self.__gpuStreaming:
            self.__gpuPreparedEnd = range_end


            
            

    def __generateAnalysis(self, timestamp):
        #[1]: Instances
        positions_def = self.__positions_def
        positions     = self.__positions
        simAnalyzers  = self.__analyzers
        aKwargs       = self.__analysisKwargs
        inputCaches = getattr(self, '_Simulation__neuralNetworkInputCaches', {})
        self.__neuralNetworkInputCaches = inputCaches
        dRaw = self.__data_raw
        dAgg = self.__data_agg
        dTSs = self.__data_timestamps
        lcas = self.__lastClosedAggregations
        lTSs = self.__lastClosedAggregations_timestamps
        aggregators    = self.__aggregators
        func_aGen      = analyzers.analysisGenerator
        func_lAnalysis = analyzers.linearizeAnalysis
        func_gnitt     = auxiliaries.getNextIntervalTickTimestamp
        las = dict()

        #[2]: Generate Analysis and Handle Generated Analysis Results
        for symbol, position in positions.items():
            #[2-1]: Instances
            gr_symbol = position['GR']
            if gr_symbol is None or not (gr_symbol[0] <= timestamp <= gr_symbol[1]):
                continue
            position_def    = positions_def[symbol]
            precisions      = position_def['precisions']
            dRaw_symbol     = dRaw[symbol]
            dAgg_symbol     = dAgg[symbol]
            dTSs_symbol     = dTSs[symbol]
            dTSs_symbol_raw = dTSs_symbol['raw']
            lcas_symbol     = lcas[symbol]
            lTSs_symbol     = lTSs[symbol]
            analyzer        = simAnalyzers[position_def['currencyAnalysisConfigurationCode']]
            aKwargs_symbol  = aKwargs[symbol]
            aParams         = analyzer['analysisParams']
            atp_sorted      = analyzer['analysisToProcess_sorted']
            engine = getattr(self, '_Simulation__combinedEngines', {}).get(symbol)
            requirements = engine.retention if engine is not None else None
            historyTimestamp = getHistoryTimestamp if engine is not None else func_gnitt

            #[2-3]: Analysis Generation
            bdRawTS_remove_min = None
            deferredNNA = []
            retention = {}
            updatedIntervals = {}
            for iID in dAgg_symbol:
                #[2-3-1]: Instances
                aggTS = func_gnitt(intervalID = iID, timestamp = timestamp, nTicks = 0)
                updatedIntervals[iID] = aggTS
                dAgg_symbol_iID    = dAgg_symbol[iID]
                dTSs_symbol_iID    = dTSs_symbol[iID]
                lcas_symbol_iID    = lcas_symbol[iID]
                lTSs_symbol_iID    = lTSs_symbol[iID]
                aParams_iID        = aParams[iID]
                atp_sorted_iID     = atp_sorted[iID]
                aKwargs_symbol_iID = aKwargs_symbol[iID]

                #[2-3-2]: Aggregation
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    dRaw_symbol_target     = dRaw_symbol[target]
                    dAgg_symbol_iID_target = dAgg_symbol_iID[target]
                    dTSs_symbol_iID_target = dTSs_symbol_iID[target]
                    lcas_symbol_iID_target = lcas_symbol_iID[target]
                    lTSs_symbol_iID_target = lTSs_symbol_iID[target]
                    aggregator = aggregators[target]
                    if aggTS not in dAgg_symbol_iID_target:
                        dTSs_symbol_iID_target.append(aggTS)
                    aggregator(dataRaw        = dRaw_symbol_target,
                                dataAgg        = dAgg_symbol_iID_target,
                                lastClosedAggs = lcas_symbol_iID_target,
                                rawOpenTS      = timestamp,
                                aggOpenTS      = aggTS,
                                aggIntervalID  = iID,
                                precisions     = precisions)
                    if aggTS in lcas_symbol_iID_target:
                        if not lTSs_symbol_iID_target or lTSs_symbol_iID_target[-1] != aggTS:
                            lTSs_symbol_iID_target.append(aggTS)

                #[2-3-3]: Analysis Generation
                nAR_keeps    = dict()
                nBD_keep_max = 1
                for aType, aCode in atp_sorted_iID:
                    if aType == 'NNA':
                        deferredNNA.append((iID, aCode))
                        continue
                    dAgg_symbol_iID_aCode = dAgg_symbol_iID[aCode]
                    dTSs_symbol_iID_aCode = dTSs_symbol_iID[aCode]
                    if aggTS not in dAgg_symbol_iID_aCode:
                        dTSs_symbol_iID_aCode.append(aggTS)
                    nAR_keep, nBD_keep = func_aGen(analysisType    = aType,
                                                    timestamp       = aggTS,
                                                    analysisResults = dAgg_symbol_iID_aCode,
                                                    **aKwargs_symbol_iID,
                                                    **aParams_iID[aCode])
                    nAR_keeps[aCode] = nAR_keep+1
                    if nBD_keep_max < nBD_keep: nBD_keep_max = nBD_keep 
                nBD_keep_max += 1

                retention[iID] = [nAR_keeps, nBD_keep_max]

            # Complete every ordinary interval before any neural-network analysis.
            for iID, aCode in deferredNNA:
                aggTS = func_gnitt(intervalID = iID, timestamp = timestamp, nTicks = 0)
                results = dAgg_symbol[iID][aCode]
                timestamps = dTSs_symbol[iID][aCode]
                if aggTS not in results:
                    timestamps.append(aggTS)
                nAR_keep, nBD_keep = func_aGen(analysisType = 'NNA', timestamp = aggTS,
                                               analysisResults = results,
                                               rawTimestamp = timestamp, dataRaw = dRaw_symbol,
                                               dataAggregated = dAgg_symbol,
                                               neuralNetworkInputCaches = inputCaches.setdefault((symbol, iID), {}),
                                               **aKwargs_symbol[iID], **aParams[iID][aCode])
                retention[iID][0][aCode] = nAR_keep+1
                retention[iID][1] = max(retention[iID][1], nBD_keep+1)

            if engine is not None:
                engine.advanceBefore(timestamp+60)
            combinedResults = engine.update(timestamp, timestamp+60, dRaw_symbol, dAgg_symbol, updatedIntervals = updatedIntervals) if engine is not None else {}
            if engine is not None:
                self.__combinedLinearized[symbol] = combinedResults

            for iID, (nAR_keeps, nBD_keep_max) in retention.items():
                if requirements is not None:
                    nBD_keep_max = max(nBD_keep_max, requirements['base'].get(iID, 0)+1)
                    for code, length in requirements['analysis'].get(iID, {}).items():
                        nAR_keeps[code] = max(nAR_keeps[code], length+1)
                aggTS = func_gnitt(intervalID = iID, timestamp = timestamp, nTicks = 0)
                dAgg_symbol_iID = dAgg_symbol[iID]
                dTSs_symbol_iID = dTSs_symbol[iID]
                lcas_symbol_iID = lcas_symbol[iID]
                lTSs_symbol_iID = lTSs_symbol[iID]
                #[2-3-4]: Memory Optimization (Analysis & Aggregated Base Data)
                #---[2-3-4-1]: Analysis
                for aCode, nAr_keep in nAR_keeps.items():
                    arTS_remove_min = historyTimestamp(intervalID = iID, timestamp = aggTS, nTicks = -(nAr_keep-1))-1
                    dAgg_symbol_iID_aCode = dAgg_symbol_iID[aCode]
                    dTSs_symbol_iID_aCode = dTSs_symbol_iID[aCode]
                    while dTSs_symbol_iID_aCode and dTSs_symbol_iID_aCode[0] <= arTS_remove_min:
                        ts_remove = dTSs_symbol_iID_aCode.popleft()
                        del dAgg_symbol_iID_aCode[ts_remove]
                #---[2-3-4-2]: Base Data
                bdTS_remove_min = historyTimestamp(intervalID = iID, timestamp = aggTS, nTicks = -(nBD_keep_max-1))-1
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    dAgg_symbol_iID_target = dAgg_symbol_iID[target]
                    dTSs_symbol_iID_target = dTSs_symbol_iID[target]
                    lcas_symbol_iID_target = lcas_symbol_iID[target]
                    lTSs_symbol_iID_target = lTSs_symbol_iID[target]
                    #[2-3-4-2-1]: Last Aggregated Data
                    while dTSs_symbol_iID_target and dTSs_symbol_iID_target[0] <= bdTS_remove_min:
                        ts_remove = dTSs_symbol_iID_target.popleft()
                        del dAgg_symbol_iID_target[ts_remove]
                    #[2-3-4-2-2]: Last Closed Aggregation
                    while lTSs_symbol_iID_target and lTSs_symbol_iID_target[0] <= bdTS_remove_min:
                        ts_remove = lTSs_symbol_iID_target.popleft()
                        del lcas_symbol_iID_target[ts_remove]
                if bdRawTS_remove_min is None or bdTS_remove_min < bdRawTS_remove_min: bdRawTS_remove_min = bdTS_remove_min

            if requirements is not None and requirements['raw']:
                rawThreshold = func_gnitt(intervalID = KLINTERVAL, timestamp = timestamp, nTicks = -requirements['raw'])-1
                bdRawTS_remove_min = rawThreshold if bdRawTS_remove_min is None else min(bdRawTS_remove_min, rawThreshold)
            if bdRawTS_remove_min is None:
                bdRawTS_remove_min = timestamp-1
            #[2-4]: Memory Optimization (Raw Base Data)
            for target in ('kline', 'depth', 'aggTrade', 'metric'):
                dRaw_target     = dRaw_symbol[target]
                dTSs_raw_target = dTSs_symbol_raw[target]
                while dTSs_raw_target and dTSs_raw_target[0] <= bdRawTS_remove_min:
                    ts_remove = dTSs_raw_target.popleft()
                    del dRaw_target[ts_remove]

            #[2-5]: Analysis Result Linearization
            la = func_lAnalysis(dataRaw        = dRaw_symbol,
                                dataAggregated = dAgg_symbol, 
                                analysisPairs  = atp_sorted, 
                                timestamp      = timestamp)
            
            la.update(combinedResults)
            #[2-6]: Linearized Analysis Results
            las[symbol] = la

        #[3]: Linearized Analyses Return
        return las
    
    def __handleAnalysisResults(self, timestamp, linearizedAnalyses):
        #[1]: Instances
        positions     = self.__positions
        positions_def = self.__positions_def

        #[2]: Generate Analysis and Handle Generated Analysis Results
        for symbol, position in positions.items():
            #[2-1]: Instances
            gr_symbol = position['GR']
            if gr_symbol is None or not (gr_symbol[0] <= timestamp <= gr_symbol[1]):
                continue
            position_def = positions_def[symbol]
            precisions   = position_def['precisions']
            tcTracker    = position['tradeControlTracker']
            cp           = position['currentPrice']
            tc           = self.__tradeConfigurations[position_def['tradeConfigurationCode']]
    
            #[2-2]: Strategy Evaluation
            try:
                tradeHandlers = strategy.evaluateTradingDecision(symbol              = symbol,
                                                                  timestamp           = timestamp,
                                                                  analysis            = linearizedAnalyses[symbol],
                                                                  assets              = self.__assets,
                                                                  positions           = self.__positions,
                                                                  configuration       = tc,
                                                                  tracker             = tcTracker,
                                                                  orders              = self.__orders,
                                                                  positionDefinitions = self.__positions_def)
            except Exception as e:
                print(termcolor.colored(f"[SIMULATOR{self.simulatorIndex}] An Unexpected Error Occurred During Strategy Evaluation In Simulation.\n"
                                        f" * Simulation Code: {self.__simulationCode}\n"
                                        f" * Position Symbol: {symbol}\n"
                                        f" * Timestamp:       {timestamp}\n"
                                        f" * Error:           {e}\n"
                                        f" * Detailed Trace:  {traceback.format_exc()}",
                                        'light_red'))
                continue

            #[2-3]: Update Trade Handlers
            position_ths = position['_tradeHandlers']
            tc_orderType   = tc['orderType']
            tc_orderOffset = tc['orderOffset']
            for handler in tradeHandlers:
                thType = handler.action
                side = handler.side
                th_orderType = handler.orderType or tc_orderType
                if th_orderType == 'ADAPTIVE':
                    if thType == 'CLEAR': th_orderType = 'MARKET'
                    else:                 th_orderType = 'LIMIT'
                if th_orderType == 'LIMIT':
                    if handler.price is not None: price = round(handler.price, precisions['price'])
                    elif side == 'BUY':           price = round(cp*(1-tc_orderOffset), precisions['price'])
                    elif side == 'SELL':          price = round(cp*(1+tc_orderOffset), precisions['price'])
                else:
                    price = cp
                th = {'type':       thType,
                      'orderType':  th_orderType,
                      'side':       side,
                      'tefVal':     handler.sizeValue,
                      'sizeType':   handler.sizeType,
                      'sizeValue':  handler.sizeValue,
                      'reduceOnly': handler.reduceOnly,
                      'expiration': handler.expiration,
                      'strategyID': handler.strategyID,
                      'tradeConfigurationCode': position_def['tradeConfigurationCode'],
                      'timestamp':  timestamp,
                      'price':      price}
                position_ths.append(th)


#Simulation Process END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    def __saveGPUCompatibleResults(self):
        self.__procStatus        = 'SAVING'
        if self.__device != 'GPU':
            self.__simulationSummary = self.__generateSimulationSummary()
        self.ipcA.sendFAR(targetProcess  = 'SIMULATIONMANAGER',
                          functionID     = 'saveSimulationData',
                          functionParams = {'simulationCode':                 self.__simulationCode,
                                            'simulationRange':                self.__simulationRange,
                                            'currencyAnalysisConfigurations': self.__currencyAnalysisConfigurations,
                                            'tradeConfigurations':            self.__tradeConfigurations,
                                            'considerSlippage':               self.__considerSlippage,
                                            'inferencePrecision':             getattr(self,'_Simulation__inferencePrecision',32),
                                            **({'enginePrecision': self.__precision,
                                                'analysisPrecision': getattr(self,'_Simulation__analysisPrecision',self.__precision),
                                                'strategyParameterPrecision': getattr(self,'_Simulation__strategyParameterPrecision',self.__precision)}
                                               if self.__device=='GPU' else {}),
                                            'assets':                         self.__assets_def,
                                            'positions':                      self.__positions_def,
                                            'creationTime':                   self.__creationTime,
                                            'tradeLogs':                      self.__tradeLogs,
                                            'periodicReports':                self.__periodicReports,
                                            'simulationSummary':              self.__simulationSummary,
                                            **({'partialLimitFills': True} if self.__partialLimitFills else {})},
                          farrHandler    = self.__farr_onSimulationDataSaveRequestResponse)
