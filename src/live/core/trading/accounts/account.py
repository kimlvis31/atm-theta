#ATM Modules
from common.constants import KLINDEX_OPENTIME, KLINDEX_CLOSETIME, KLINDEX_OPENPRICE, KLINDEX_CLOSEPRICE, KLINDEX_HIGHPRICE, KLINDEX_LOWPRICE, KLINDEX_CLOSED
from common.comm import ipc
import auxiliaries
from live.core import paper_timing
from live.core.cli.aaf import safeActivationError
from common.trade_core import fees, margin, order_filters, order_formatting, trade_control_tracker, order_sizing
import constants
from common.trade_strat import strategy
from common.trade_strat.strategy_loader import DEFAULT_ANALYSIS_HISTORY_SIZE, getAnalysisHistorySize

#Python Modules
import time
import termcolor
import bcrypt
import math
import base64
import traceback
from datetime                                  import datetime
from collections                               import deque
from cryptography.fernet                       import Fernet
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

#Constants
#System -------------------------------------------------------------------------------------------
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

KLINTERVAL   = constants.KLINTERVAL
KLINTERVAL_S = constants.KLINTERVAL_S
#System END ---------------------------------------------------------------------------------------



#Account Identity & Control -----------------------------------------------------------------------
ACCOUNT_TYPE_VIRTUAL    = 'VIRTUAL'
ACCOUNT_TYPE_ACTUAL     = 'ACTUAL'
ACCOUNT_STATUS_INACTIVE = 'INACTIVE'
ACCOUNT_STATUS_ACTIVE   = 'ACTIVE'
_ACCOUNT_READABLEASSETS  = ('USDT', 'USDC')
_ACCOUNT_ASSETPRECISIONS = {'USDT': 8,
                            'USDC': 8}
_ACCOUNT_BASEASSETALLOCATABLERATIO              = 0.95
_ACCOUNT_PERIODICREPORT_ANNOUNCEMENTINTERVAL_NS = 60*1e9
_ACCOUNT_PERIODICREPORT_INTERVALID              = auxiliaries.KLINE_INTERVAL_ID_5m
#Account Identity & Control END -------------------------------------------------------------------



#Announcement Auxilliaries ------------------------------------------------------------------------
_GUIANNOUCEMENT_ASSETDATANAMES = {'marginBalance',
                                  'walletBalance',
                                  'isolatedWalletBalance',
                                  'isolatedPositionInitialMargin',
                                  'crossWalletBalance',
                                  'openOrderInitialMargin',
                                  'crossPositionInitialMargin',
                                  'crossMaintenanceMargin',
                                  'unrealizedPNL',
                                  'isolatedUnrealizedPNL',
                                  'crossUnrealizedPNL',
                                  'availableBalance',
                                  'assumedRatio',
                                  'allocatableBalance',
                                  'allocationRatio',
                                  'allocatedBalance',
                                  'weightedAssumedRatio',
                                  'commitmentRate',
                                  'riskLevel'}
_GUIANNOUCEMENT_POSITIONDATANAMES = {'tradeStatus',
                                     'tradable',
                                     'currencyAnalysisCode',
                                     'tradeConfigurationCode',
                                     'tradeControlTracker',
                                     'quantity',
                                     'entryPrice',
                                     'leverage',
                                     'isolated',
                                     'isolatedWalletBalance',
                                     'positionInitialMargin',
                                     'openOrderInitialMargin',
                                     'maintenanceMargin',
                                     'currentPrice',
                                     'unrealizedPNL',
                                     'liquidationPrice',
                                     'assumedRatio',
                                     'allocatedBalance',
                                     'maxAllocatedBalance',
                                     'weightedAssumedRatio',
                                     'commitmentRate',
                                     'riskLevel'}
_VIRTUALACCOUNTDBANNOUNCEMENT_ASSETDATANAMES = {'crossWalletBalance',}
_VIRTUALACCOUNTDBANNOUNCEMENT_POSITIONDATANAMES = {'quantity',
                                                   'entryPrice',
                                                   'leverage',
                                                   'isolated',
                                                   'isolatedWalletBalance'}
#Announcement Auxilliaries END --------------------------------------------------------------------



#Trade Constants ----------------------------------------------------------------------------------
_TRADINGFEE                                   = fees.TRADINGFEE
_TRADE_ANALYSISHANDLINGFILTER_KLINECLOSEPRICE = 0.005
_TRADE_MAXIMUMOCRGENERATIONATTEMPTS           = 5
_TRADE_TRADEHANDLER_LIFETIME_NS               = int(KLINTERVAL_S*1e9/5)
_TRADE_OPENORDERDETECTIONTHRESHOLD_NS         = int(20*1e9)
_ACCOUNT_CONTROL_TIMEOUT_NS                  = int(60*1e9)
#Trade Constants END ------------------------------------------------------------------------------



class Account:
    from common import diagnostics as __diagnostics
    from common.logs.logger import getLogger as __getCoreLogger
    __coreLog = __getCoreLogger('live.core.trading.accounts.account')
    from live.core.trading.accounts.order_retry_guard import fresh_snapshot as __freshSnapshot, clear_residual as __clearResidual, creation_failure_kind as __creationFailureKind, automated_clear as __automatedClear, clear_rejection_quantity as __clearRejectionQuantity
    __freshSnapshot = staticmethod(__freshSnapshot)
    __clearResidual = staticmethod(__clearResidual)
    __creationFailureKind = staticmethod(__creationFailureKind)
    __automatedClear = staticmethod(__automatedClear)
    __clearRejectionQuantity = staticmethod(__clearRejectionQuantity)

    # Shared by every account in the TradeManager process, including regenerations.
    # Keep initialization inside the class for the offline class-only loaders.
    from secrets import token_hex as __clientOrderToken
    from threading import Lock as __clientOrderLock
    __clientOrderIDSession = __clientOrderToken(8)
    __clientOrderIDLock = __clientOrderLock()
    __clientOrderIDSequence = 0

    @staticmethod
    def __nextClientOrderID():
        with Account.__clientOrderIDLock:
            sequence = Account.__clientOrderIDSequence
            if sequence >= 0x1000000000000:
                raise OverflowError('Client order ID sequence exhausted')
            Account.__clientOrderIDSequence = sequence + 1
        # 8 prefix + 16 session + 12 sequence characters; never reuse on clock rollback.
        return f'ATMTHETA{Account.__clientOrderIDSession}{sequence:012x}'

    #Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, 
                 ipcA, 
                 tmConfig,
                 accountStorage,
                 currencies, 
                 currencies_lastKline, 
                 virtualServer,
                 currencyAnalyses,
                 tradeConfigurations,
                 localID,
                 accountType,
                 buid,
                 hashedPassword,
                 assets             = None,
                 positions          = None,
                 lastPeriodicReport = None):
        
        #[1]: System
        self.__ipcA                 = ipcA
        self.__tmConfig             = tmConfig
        self.__accountStorage       = accountStorage
        self.__currencies           = currencies
        self.__currencies_lastKline = currencies_lastKline
        self.__virtualServer        = virtualServer
        self.__currencyAnalyses     = currencyAnalyses
        self.__tradeConfigurations  = tradeConfigurations

        #[2]: Identity
        self.__localID        = localID
        self.__accountType    = accountType
        self.__buid           = None if accountType == ACCOUNT_TYPE_VIRTUAL else int(buid)
        self.__hashedPassword = hashedPassword

        #[3]: Trade Control
        self.__assets                       = dict()
        self.__positions                    = dict()
        self.__status                       = ACCOUNT_STATUS_ACTIVE if accountType == ACCOUNT_TYPE_VIRTUAL else ACCOUNT_STATUS_INACTIVE
        self.__tradeStatus                  = False
        self.__tradeConfigurations_loaded   = dict()
        self.__tradeConfigurations_attached = dict()

        #[4]: Request Control
        self.__binanceInstanceGeneration_rID    = None
        self.__binanceInstanceGeneration_result = None
        self.__accountControlRequest            = None
        self.__accountControlResult             = None
        self.__tradeStatusClearRequired         = False

        #[5]: Periodic Report
        self.__periodicReport                  = None
        self.__periodicReport_timestamp        = None
        self.__periodicReport_lastAnnounced_ns = 0

        #[6]: Assets & Positions Preparation
        assets_ip    = assets
        positions_ip = positions
        assets       = self.__assets
        positions    = self.__positions
        db_uReqs = []
        isNew    = ((assets_ip is None) and (positions_ip is None) and (lastPeriodicReport is None))
        #---[6-1]: Initialization Data Read
        if not isNew:
            self.__update_from_DB(assets             = assets_ip, 
                                  positions          = positions_ip,
                                  lastPeriodicReport = lastPeriodicReport)
            
        #---[6-2]: Assets Formatting
        for assetName in _ACCOUNT_READABLEASSETS: 
            if assetName in assets:
                continue
            self.__formatNewAsset(assetName = assetName)
            db_uReqs.append(((localID, 'assets', assetName, '#NEW#'), assets[assetName].copy()))

        #---[6-3]: Positions Formatting
        for symbol, currency in self.__currencies.items():
            if currency['quoteAsset'] not in _ACCOUNT_READABLEASSETS:
                continue
            if symbol in positions:
                continue
            self.__formatNewPosition(symbol       = symbol,
                                     contractType = currency['contractType'],
                                     quoteAsset   = currency['quoteAsset'],
                                     precisions   = currency['precisions'])
            db_uReqs.append(((localID, 'positions', symbol, '#NEW#'), positions[symbol].copy()))

        #---[6-4]: Database Update Request Dispatch
        if isNew:
            self.__accountStorage.queueWrite(functionID     = 'addAccountDescription',
                                             functionParams = {'localID':            localID,
                                                               'accountDescription': self.getAccountDescription()})
        elif db_uReqs:
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': db_uReqs})
    #Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


    #IPC Handlers ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __farr_onBinanceInstanceGenerationRequestResponse(self, responder, requestID, functionResult):
        #[1]: Source Check
        if responder != 'BINANCEAPI':
            return
        
        #[2]: Request ID Check
        if requestID != self.__binanceInstanceGeneration_rID:
            return

        if (not isinstance(functionResult, dict) or type(functionResult.get('result')) is not bool or
                (functionResult['result'] is True and functionResult.get('failType') is not None)):
            self.__binanceInstanceGeneration_rID = None
            self.__binanceInstanceGeneration_result = {'result': False, 'message': 'Invalid Activation Response',
                                                       'failType': 'INVALIDRESPONSE'}
            return

        #[3]: Result Handling
        fr_result   = functionResult['result']
        fr_failType = functionResult.get('failType',     None)
        diagnostics = safeActivationError(functionResult)
        if fr_result:
            #[3-1]: Status Update & Announcement
            self.__status = ACCOUNT_STATUS_ACTIVE
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                    prdAddress    = ('ACCOUNTS', self.__localID, 'status'), 
                                    prdContent    = ACCOUNT_STATUS_ACTIVE)
            self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                functionID     = 'onAccountUpdate', 
                                functionParams = {'updateType':     'UPDATED_STATUS', 
                                                  'updatedContent': self.__localID}, 
                                farrHandler    = None)
        self.__binanceInstanceGeneration_rID = None

        #[4]: Result Buffer Update
        if fr_result: 
            rb_msg = None
        else:
            if   fr_failType == 'FUTURESDISABLED':      rb_msg = "Futures Disabled, Check API Permissions"
            elif fr_failType == 'UIDMISMATCH':          rb_msg = "BUID Mismatch"
            elif fr_failType == 'UNEXPECTEDERROR':      rb_msg = "Unexpected Activation Error"
            elif fr_failType == 'SERVERUNAVAILABLE':    rb_msg = "Server Unavailable"
            elif fr_failType == 'OPENORDERCLEARFAILED': rb_msg = "ATM Open Orders Clearing Failed"
            elif fr_failType == 'ACTIVATIONERROR' and diagnostics:
                rb_msg = diagnostics['errorStage'] + ': ' + diagnostics['errorCode']
            else:                                       rb_msg = "Activation Failed"
        self.__binanceInstanceGeneration_result = {'result':  fr_result,
                                                   'message': rb_msg,
                                                   'failType': fr_failType}
        self.__binanceInstanceGeneration_result.update(diagnostics)
    
    def __farr_onATMOpenOrdersCancellationResponse(self, responder, requestID, functionResult):
        control = self.__accountControlRequest
        if responder != 'BINANCEAPI' or control is None or requestID != control['requestID']:
            return
        if control['stage'] != 'CANCELING':
            return
        control['requestID'] = None
        if not isinstance(functionResult, dict) or functionResult.get('result') is not True:
            message = functionResult.get('failType', 'Invalid Cancellation Response') if isinstance(functionResult, dict) else 'Cancellation Confirmation Failed'
            self.__completeAccountControl(False, message)
            return
        control['stage'] = 'SETTLING'
        control['confirmedCancellationAt'] = time.time()

    def __farr_onAccountInstanceRemovalResponse(self, responder, requestID, functionResult):
        control = self.__accountControlRequest
        if responder != 'BINANCEAPI' or control is None or requestID != control['requestID']:
            return
        if control['stage'] != 'REMOVING':
            return
        control['requestID'] = None
        if not isinstance(functionResult, dict) or functionResult.get('result') is not True:
            message = functionResult.get('failType', 'Invalid Removal Response') if isinstance(functionResult, dict) else 'Account Instance Removal Confirmation Failed'
            self.__completeAccountControl(False, message)
            return
        if control['operation'] == 'REMOVEACCOUNT':
            self.__removeAccountData()
        else:
            self.__deactivateAccountData()
        self.__completeAccountControl(True, None)

    def __farr_onPositionControlResponse(self, responder, requestID, functionResult):
        #[1]: Source Check
        if responder != 'BINANCEAPI':
            return
        
        #[2]: ID Check
        if not isinstance(functionResult, dict):
            return
        if functionResult['localID'] != self.__localID:
            return
        
        #[3]: Response Handling
        self.__onPositionControlResponse(functionResult = functionResult,
                                         requestID      = requestID)
    #IPC Handlers END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------




    
    #Internal Handlers ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #<Account Update>
    def __update_from_DB(self, assets, positions, lastPeriodicReport):
        #[1]: Instances
        assets_ip    = assets
        positions_ip = positions
        assets       = self.__assets
        positions    = self.__positions
        tcs_loaded   = self.__tradeConfigurations_loaded
        func_rptca = self.__registerPositionToCurrencyAnalysis
        func_rptc  = self.__registerPositionTradeConfiguration
        func_cpt   = self.__checkPositionTradability

        #[2]: Assets Formatting
        for assetName in assets_ip:
            self.__formatNewAsset(assetName = assetName)

        #[3]: Positions Formatting
        for symbol, position_ip in positions_ip.items():
            self.__formatNewPosition(symbol       = symbol,
                                     contractType = position_ip['contractType'],
                                     quoteAsset   = position_ip['quoteAsset'],
                                     precisions   = position_ip['precisions'])

        #[4]: Read Positions Data
        for symbol, position_ip in positions_ip.items():
            #[4-1]: Instances
            asset    = assets[position_ip['quoteAsset']]
            position = positions[symbol]

            #[4-2]: Direct Values Import & Formatting
            position['tradeStatus']             = position_ip['tradeStatus']
            position['reduceOnly']              = position_ip['reduceOnly']
            position['stopTradeOnFSL']          = position_ip['stopTradeOnFSL']
            position['stopTradeOnUnknownTrade'] = position_ip['stopTradeOnUnknownTrade']
            func_rptc(symbol  = symbol, tradeConfigurationCode = position_ip['tradeConfigurationCode'])
            func_rptca(symbol = symbol, currencyAnalysisCode   = position_ip['currencyAnalysisCode'])
            func_cpt(symbol   = symbol)
            tcTracker = position_ip['tradeControlTracker']
            tcTracker['teff_model'] = dict()
            position['tradeControlTracker']   = tcTracker
            if tcTracker.get('clearSafety', {}).get('pending'):
                # OCRs are not persisted. Restart cannot prove a dispatched
                # reduce-only order terminal; require explicit settlement.
                tcTracker['clearSafety']['uncertain'] = True
            clearSafety = tcTracker.get('clearSafety')
            if clearSafety is not None and self.__diagnostics.enabled():
                clearSafety['incomplete'] = True
                self.__diagnostics.incident('clear_incomplete', trace=clearSafety['trace'], symbol=symbol,
                                            stage='clear', reason='restored_incomplete')
                if clearSafety.get('uncertain'):
                    self.__diagnostics.incident('order_state_uncertain', trace=clearSafety['trace'], symbol=symbol)
                if clearSafety.get('retryLimit'):
                    self.__diagnostics.incident('order_retry_limit', trace=clearSafety['trace'], symbol=symbol,
                                                stage='clear', reason='restored_limit')
            position['assumedRatio']          = position_ip['assumedRatio']
            position['maxAllocatedBalance']   = position_ip['maxAllocatedBalance']
            position['abruptClearingRecords'] = deque(position_ip['abruptClearingRecords'])

            #[4-3]: Compute others
            tc = tcs_loaded.get(position['tradeConfigurationCode'], None)
            if tc is not None: 
                position['weightedAssumedRatio'] = position['assumedRatio']*tc['leverage']

        #[5]: Read Assets Data
        for assetName, asset_ip in assets_ip.items():
            #[5-1]: Instances
            asset = assets[assetName]

            #[5-2]: Direct values import
            asset['allocationRatio'] = asset_ip['allocationRatio']

            #[5-3]: Compute others
            asset['assumedRatio']         = sum(positions[symbol]['assumedRatio']         for symbol in asset['_positionSymbols'])
            asset['weightedAssumedRatio'] = sum(positions[symbol]['weightedAssumedRatio'] for symbol in asset['_positionSymbols'] if (positions[symbol]['weightedAssumedRatio'] is not None))

        #[6]: Last Periodic Report
        if lastPeriodicReport is not None:
            self.__periodicReport           = lastPeriodicReport['report']
            self.__periodicReport_timestamp = lastPeriodicReport['timestamp']
    
    def __update(self, assets, positions):
        #[1]: Instances
        lID                  = self.__localID
        aType                = self.__accountType
        currencies_lastKline = self.__currencies_lastKline
        assets_ip            = assets
        positions_ip         = positions
        assets               = self.__assets
        positions            = self.__positions
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR
        func_tct    = self.__trade_checkTrade
        func_rab    = self.__releaseAllocatedBalance
        func_cpt    = self.__checkPositionTradability
        func_rmtalu = self.__requestMarginTypeAndLeverageUpdate
        func_clp    = margin.computeLiquidationPrice

        #[2]: Save previous data
        assets_prev    = {assetName: {dKey: asset[dKey]    for dKey in _GUIANNOUCEMENT_ASSETDATANAMES}    for assetName, asset    in assets.items()}
        position_fields = getattr(Account, '_Account__positionAnnouncementFields', None)
        if position_fields is None:
            position_fields = Account.__positionAnnouncementFields = tuple(_GUIANNOUCEMENT_POSITIONDATANAMES)
        positions_prev = []
        for symbol, position in positions.items():
            positions_prev.append(symbol)
            for dKey in position_fields:
                positions_prev.append(position[dKey])

        #[2]: Read Positions Data
        for symbol, position_ip in positions_ip.items():
            #[2-1]: Instances
            position  = positions[symbol]
            asset     = assets[position['quoteAsset']]
            lastKline = currencies_lastKline.get(symbol, None)

            #[2-2]: Current Price Update
            lk_cp = None if lastKline is None else lastKline[KLINDEX_CLOSEPRICE]
            if lk_cp is not None:
                position['currentPrice'] = lk_cp

            #[2-3]: Trade Check
            ocr = position['_orderCreationRequest']
            if position.get('_uncertainOrder') is not None:
                self.__settleUncertainOrder(symbol, position_ip['quantity'])
            if ocr is None or ocr['lastRequestReceived'] or ocr.get('_clearAwaitingSnapshot'):
                if position['quantity'] is not None:
                    func_tct(symbol         = symbol, 
                             quantity_new   = position_ip['quantity'], 
                             entryPrice_new = position_ip['entryPrice'])
                ocr = position['_orderCreationRequest']
                if ocr is None or ocr['status'] == 'SETTLED':
                    position['quantity']   = position_ip['quantity']
                    position['entryPrice'] = position_ip['entryPrice']
                    if position['quantity'] == 0 and 0 < position['allocatedBalance']:
                        func_rab(symbol = symbol)

            #[2-4]: Margin & PNL Data (Always Synced)
            position['isolatedWalletBalance']  = position_ip['isolatedWalletBalance']
            position['positionInitialMargin']  = position_ip['positionInitialMargin']
            position['openOrderInitialMargin'] = position_ip['openOrderInitialMargin']
            position['maintenanceMargin']      = position_ip['maintenanceMargin']
            position['unrealizedPNL']          = position_ip['unrealizedPNL']

            #[2-5]: Position Setup Identity
            position['leverage'] = position_ip['leverage']
            position['isolated'] = position_ip['isolated']
            func_cpt(symbol    = symbol)
            func_rmtalu(symbol = symbol)
            if position['isolated']:
                asset['_positionSymbols_isolated'].add(symbol)
                asset['_positionSymbols_crossed'].discard(symbol)
            else:
                asset['_positionSymbols_crossed'].add(symbol)
                asset['_positionSymbols_isolated'].discard(symbol)
                
        #[3]: Read Assets Data
        for assetName, asset_ip in assets_ip.items():
            #[3-1]: Asset
            asset = assets[assetName]

            #[3-2]: Base Balances
            asset['marginBalance']      = asset_ip['marginBalance']
            asset['walletBalance']      = asset_ip['walletBalance']
            asset['crossWalletBalance'] = asset_ip['crossWalletBalance']
            asset['availableBalance']   = asset_ip['availableBalance']

            #[3-3]: Computed Values
            asset['isolatedWalletBalance']         = sum(val                               for symbol in asset['_positionSymbols_isolated'] if (val := positions[symbol]['isolatedWalletBalance'])  is not None)
            asset['isolatedPositionInitialMargin'] = sum(val                               for symbol in asset['_positionSymbols_isolated'] if (val := positions[symbol]['positionInitialMargin'])  is not None)
            asset['openOrderInitialMargin']        = sum(val                               for symbol in asset['_positionSymbols']          if (val := positions[symbol]['openOrderInitialMargin']) is not None)
            asset['crossPositionInitialMargin']    = sum(val                               for symbol in asset['_positionSymbols_crossed']  if (val := positions[symbol]['positionInitialMargin'])  is not None)
            asset['crossMaintenanceMargin']        = sum(val                               for symbol in asset['_positionSymbols_crossed']  if (val := positions[symbol]['maintenanceMargin'])      is not None)
            asset['isolatedUnrealizedPNL']         = sum(val                               for symbol in asset['_positionSymbols_isolated'] if (val := positions[symbol]['unrealizedPNL']) is not None)
            asset['crossUnrealizedPNL']            = sum(val                               for symbol in asset['_positionSymbols_crossed']  if (val := positions[symbol]['unrealizedPNL']) is not None)
            asset['assumedRatio']                  = sum(positions[symbol]['assumedRatio'] for symbol in asset['_positionSymbols'])
            asset['weightedAssumedRatio']          = sum(val                               for symbol in asset['_positionSymbols'] if (val := positions[symbol]['weightedAssumedRatio']) is not None)
            asset['unrealizedPNL']                 = asset['isolatedUnrealizedPNL']+asset['crossUnrealizedPNL']
            asset['allocatableBalance']            = round(max(0.0, asset['walletBalance'])*_ACCOUNT_BASEASSETALLOCATABLERATIO*asset['allocationRatio'], _ACCOUNT_ASSETPRECISIONS[assetName])
        
        #[4]: Balance Allocation Recovery
        for assetName, asset in assets.items():
            for symbol in asset['_positionSymbols']:
                position   = positions[symbol]
                qPrecision = position['precisions']['quote']
                if position['quantity'] != 0 and position['allocatedBalance'] == 0:
                    allocated_balance_expected = asset['allocatableBalance'] * position['assumedRatio']
                    position['allocatedBalance'] = round(min(allocated_balance_expected, position['maxAllocatedBalance']), qPrecision)

        #[5]: Balanace Over-Allocation Correction
        for assetName, asset in assets.items():
            allocatedBalanceSum = sum(positions[symbol]['allocatedBalance'] for symbol in asset['_positionSymbols'])
            if asset['allocatableBalance'] is not None and asset['allocatableBalance'] < allocatedBalanceSum:
                reduction_ratio = asset['allocatableBalance'] / allocatedBalanceSum
                allocatedBalanceSum_new = 0
                for symbol in asset['_positionSymbols']:
                    position   = positions[symbol]
                    qPrecision = position['precisions']['quote']
                    if 0 < position['allocatedBalance']:
                        position['allocatedBalance'] = round(position['allocatedBalance'] * reduction_ratio, qPrecision)
                        allocatedBalanceSum_new += position['allocatedBalance']
                allocatedBalanceSum = allocatedBalanceSum_new
            asset['allocatedBalance'] = round(allocatedBalanceSum, _ACCOUNT_ASSETPRECISIONS[assetName])

        #[6]: Update Secondary Position Data
        for symbol, position in positions.items():
            asset = assets[position['quoteAsset']]

            if position['quantity'] is None:
                position['commitmentRate']   = None
                position['liquidationPrice'] = None
                position['riskLevel']        = None
            else:
                quantity     = position['quantity']
                quantity_abs = abs(quantity)
                if quantity_abs != 0 and position['leverage'] is not None and position['allocatedBalance'] != 0: 
                    position['commitmentRate'] = round((quantity_abs*position['entryPrice']/position['leverage'])/position['allocatedBalance'], 5)
                else:                                                                                                    
                    position['commitmentRate'] = None
                
                if position['isolated']: wb = position['isolatedWalletBalance']
                else:                    wb = asset['crossWalletBalance']
                # During startup individual positions may be ready before their
                # asset totals. Keep the price unknown until every input used
                # by the existing liquidation formula is available.
                liqInputsMissing = (wb is None or position['entryPrice'] is None or
                                    position['currentPrice'] is None or position['maintenanceMargin'] is None or
                                    (not position['isolated'] and (position['unrealizedPNL'] is None or
                                                                  asset['crossMaintenanceMargin'] is None or
                                                                  asset['crossUnrealizedPNL'] is None)))
                if liqInputsMissing:
                    liqPrice = None
                else:
                    liqPrice = func_clp(positionSymbol    = symbol,
                                        walletBalance     = wb,
                                        quantity          = position['quantity'],
                                        entryPrice        = position['entryPrice'],
                                        currentPrice      = position['currentPrice'],
                                        maintenanceMargin = position['maintenanceMargin'],
                                        upnl              = position['unrealizedPNL'],
                                        isolated          = position['isolated'],
                                        mm_crossTotal     = asset['crossMaintenanceMargin'],
                                        upnl_crossTotal   = asset['crossUnrealizedPNL'])
                position['liquidationPrice'] = None if liqPrice is None else round(liqPrice, position['precisions']['price'])
                ep = position['entryPrice']
                cp = position['currentPrice']
                lp = position['liquidationPrice']
                cr = position['commitmentRate']
                if liqInputsMissing:
                    position['riskLevel'] = None
                elif ep is not None and cp is not None:
                    if lp is None: lp = 0
                    if   0 < quantity: rl = (ep-cp)/(ep-lp)
                    elif quantity < 0: rl = (cp-ep)/(lp-ep)
                    if rl < 0: rl = 0
                    if cr is None: position['riskLevel'] = rl
                    else:          position['riskLevel'] = position['commitmentRate']*rl
                else: 
                    position['riskLevel'] = None

        #[7]: Update Secondary Asset Data (Using Finalized Position Data)
        for asset in assets.values():
            cRates = [cRate for symbol in asset['_positionSymbols'] if (cRate := positions[symbol]['commitmentRate']) is not None]
            asset['commitmentRate'] = round(sum(cRates)/len(cRates), 5) if cRates else None

            rls = [rl for symbol in asset['_positionSymbols'] if (rl := positions[symbol]['riskLevel']) is not None]
            asset['riskLevel'] = round(sum(rls)/len(rls), 5) if rls else None

        #[8]: Trade Handling
        if self.__paperTimingEnabled():
            paper_timing.handling(self.__localID)
        self.__processMeasurementControl()
        self.__handleAnalysisResults()
        paperTiming = self.__paperTimingEnabled()
        if paperTiming:
            handlerQueueBefore = sum(len(position.get('_tradeHandlers') or ()) for position in positions.values())
            handlerStarted_ns = time.perf_counter_ns()
        self.__processTradeHandlers()
        if paperTiming:
            handlerElapsed_ns = time.perf_counter_ns()-handlerStarted_ns
            if self.__diagnostics.enabled():
                worker = 'a'+self.__diagnostics.trace_id('account', self.__localID)
                self.__diagnostics.observe('trade_handler_processing_ms', handlerElapsed_ns/1e6, worker=worker)
                self.__diagnostics.observe('trade_handler_queue_depth', handlerQueueBefore, worker=worker)
                if 250000000 <= handlerElapsed_ns:
                    paper_timing.slow(self.__localID, 'trade_handler_processing', handlerElapsed_ns,
                                      handlerQueueBefore, sum(len(p.get('_tradeHandlers') or ()) for p in positions.values()),
                                      len(positions))
            if 250000000 <= handlerElapsed_ns and self.__legacyPaperTimingEnabled():
                handlerQueueAfter = sum(len(position.get('_tradeHandlers') or ()) for position in positions.values())
                self.__logger(message = (f"Paper Test Trade Handler Processing Was Slow.\n"
                                         f" * Local ID:             {self.__localID}\n"
                                         f" * Positions Visited:    {len(positions)}\n"
                                         f" * Queue Depth Before:   {handlerQueueBefore}\n"
                                         f" * Queue Depth After:    {handlerQueueAfter}\n"
                                         f" * Elapsed [ms]:         {handlerElapsed_ns/1e6:.3f}"),
                              logType = 'Warning', color = 'light_yellow')
        
        #[9]: Announce Updated Data
        db_uReqs = []
        for assetName, asset_prev in assets_prev.items(): 
            asset = assets[assetName]
            for dKey, val_prev in asset_prev.items():
                val = asset[dKey]
                if val == val_prev:
                    continue
                func_sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ACCOUNTS', lID, 'assets', assetName, dKey), prdContent = val)
                func_sendFAR(targetProcess     = 'GUI', functionID = 'onAccountUpdate', functionParams = {'updateType': 'UPDATED_ASSET', 'updatedContent': (lID, assetName, dKey)}, farrHandler = None)
                if dKey in _VIRTUALACCOUNTDBANNOUNCEMENT_ASSETDATANAMES:
                    db_uReqs.append(((lID, 'assets', assetName, dKey), val))

        position_values = iter(positions_prev)
        for symbol in position_values:
            position = positions[symbol]
            for dKey in position_fields:
                val_prev = next(position_values)
                val = position[dKey]
                if val == val_prev:
                    continue
                func_sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ACCOUNTS', lID, 'positions', symbol, dKey), prdContent = val)
                func_sendFAR(targetProcess     = 'GUI', functionID = 'onAccountUpdate', functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (lID, symbol, dKey)}, farrHandler = None)
                if dKey in _VIRTUALACCOUNTDBANNOUNCEMENT_POSITIONDATANAMES:
                    db_uReqs.append(((lID, 'positions', symbol, dKey), val))

        #[10]: DB Update Request
        if aType == ACCOUNT_TYPE_VIRTUAL and db_uReqs: 
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': db_uReqs})
            
        #[11]: Update Periodic Report
        self.__updatePeriodicReport()

    def __formatPeriodicReport(self, timestamp):
        #[1]: Instances
        assets     = self.__assets
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[2]: Report Timestamp Check
        prTS = func_gnitt(intervalID = _ACCOUNT_PERIODICREPORT_INTERVALID, 
                          timestamp  = timestamp,
                          mrktReg    = None,
                          nTicks     = 0)
        if self.__periodicReport_timestamp == prTS: 
            return (prTS, None, None)

        #[3]: Previous Report Save
        if self.__periodicReport_timestamp is None:
            pr_prev   = None
            prTS_prev = None
        else:
            pr_prev   = self.__periodicReport
            prTS_prev = self.__periodicReport_timestamp

        #[4]: New Report Formatting
        pr_assets_new = dict()
        for assetName, asset in assets.items():
            mb = asset['marginBalance']
            wb = asset['walletBalance']
            cr = 0 if asset['commitmentRate'] is None else asset['commitmentRate']
            rl = 0 if asset['riskLevel']      is None else asset['riskLevel']
            pr_assets_new[assetName] = {'nTrades':             0,
                                        'nTrades_buy':         0,
                                        'nTrades_sell':        0,
                                        'nTrades_entry':       0,
                                        'nTrades_clear':       0,
                                        'nTrades_exit':        0,
                                        'nTrades_fslImmed':    0,
                                        'nTrades_fslClose':    0,
                                        'nTrades_liquidation': 0,
                                        'nTrades_forceClear':  0,
                                        'nTrades_unknown':     0,
                                        'nTrades_gain':        0,
                                        'nTrades_loss':        0,
                                        'marginBalance_open':  mb, 'marginBalance_min':  mb, 'marginBalance_max':  mb, 'marginBalance_close':  mb,
                                        'walletBalance_open':  wb, 'walletBalance_min':  wb, 'walletBalance_max':  wb, 'walletBalance_close':  wb,
                                        'commitmentRate_open': cr, 'commitmentRate_min': cr, 'commitmentRate_max': cr, 'commitmentRate_close': cr,
                                        'riskLevel_open':      rl, 'riskLevel_min':      rl, 'riskLevel_max':      rl, 'riskLevel_close':      rl,
                                        '_intervalID': _ACCOUNT_PERIODICREPORT_INTERVALID}
            
        #[5]: Report Update
        self.__periodicReport                  = pr_assets_new
        self.__periodicReport_timestamp        = prTS
        self.__periodicReport_lastAnnounced_ns = 0

        #[6]: Result Return
        return (prTS, prTS_prev, pr_prev)
   
    def __updatePeriodicReport(self):
        #[1]: Instances
        assets = self.__assets

        #[2]: Format Periodic Report
        prTS, prTS_prev, pr_prev = self.__formatPeriodicReport(timestamp = time.time())

        #[3]: Previous Report Announcement
        if prTS_prev is not None:
            self.__accountStorage.queueWrite(functionID     = 'updateAccountPeriodicReport',
                                             functionParams = {'localID':        self.__localID,
                                                               'timestamp':      prTS_prev,
                                                               'periodicReport': pr_prev})

        #[4]: Report Update
        pr = self.__periodicReport
        for assetName, asset in assets.items():
            pr_asset = pr[assetName]
            
            #[5-1]: Margin Balance
            if asset['marginBalance'] is not None:
                if pr_asset['marginBalance_open'] is None: pr_asset['marginBalance_open'] = asset['marginBalance']
                if pr_asset['marginBalance_min'] is None or asset['marginBalance'] < pr_asset['marginBalance_min']: pr_asset['marginBalance_min'] = asset['marginBalance']
                if pr_asset['marginBalance_max'] is None or pr_asset['marginBalance_max'] < asset['marginBalance']: pr_asset['marginBalance_max'] = asset['marginBalance']
                pr_asset['marginBalance_close'] = asset['marginBalance']

            #[5-2]: Wallet Balance
            if asset['walletBalance'] is not None:
                if pr_asset['walletBalance_open'] is None: pr_asset['walletBalance_open'] = asset['walletBalance']
                if pr_asset['walletBalance_min'] is None or asset['walletBalance'] < pr_asset['walletBalance_min']: pr_asset['walletBalance_min'] = asset['walletBalance']
                if pr_asset['walletBalance_max'] is None or pr_asset['walletBalance_max'] < asset['walletBalance']: pr_asset['walletBalance_max'] = asset['walletBalance']
                pr_asset['walletBalance_close'] = asset['walletBalance']

            #[5-3]: Commitment Rate
            cr = 0 if asset['commitmentRate'] is None else asset['commitmentRate']
            if cr < pr_asset['commitmentRate_min']: pr_asset['commitmentRate_min'] = cr
            if pr_asset['commitmentRate_max'] < cr: pr_asset['commitmentRate_max'] = cr
            pr_asset['commitmentRate_close'] = cr
            
            #[5-4]: Risk Level
            rl = 0 if asset['riskLevel'] is None else asset['riskLevel']
            if rl < pr_asset['riskLevel_min']: pr_asset['riskLevel_min'] = rl
            if pr_asset['riskLevel_max'] < rl: pr_asset['riskLevel_max'] = rl
            pr_asset['riskLevel_close'] = rl

        #[5]: Current Report Announcement
        t_current_ns = time.perf_counter_ns()
        if _ACCOUNT_PERIODICREPORT_ANNOUNCEMENTINTERVAL_NS <= t_current_ns-self.__periodicReport_lastAnnounced_ns:
            #[6-1]: Copy Periodic Report
            pr_copy = {assetName: pr_asset.copy() for assetName, pr_asset in pr.items()}

            #[6-2]: Announcement
            self.__accountStorage.queueWrite(functionID     = 'updateAccountPeriodicReport',
                                             functionParams = {'localID':        self.__localID,
                                                               'timestamp':      prTS,
                                                               'periodicReport': pr_copy})
            
            #[6-3]: Update Timer
            self.__periodicReport_lastAnnounced_ns = t_current_ns

    def __updatePeriodicReport_onTrade(self, symbol, side, logicSource, profit):
        #[1]: Instances
        qAsset  = self.__positions[symbol]['quoteAsset']
        asset   = self.__assets[qAsset]
        pReport = self.__periodicReport[qAsset]

        #[2]: Counters
        pReport['nTrades'] += 1
        if   side == 'BUY':  pReport['nTrades_buy']  += 1
        elif side == 'SELL': pReport['nTrades_sell'] += 1
        if   logicSource == 'ENTRY':       pReport['nTrades_entry']       += 1
        elif logicSource == 'CLEAR':       pReport['nTrades_clear']       += 1
        elif logicSource == 'EXIT':        pReport['nTrades_exit']        += 1
        elif logicSource == 'FSLIMMED':    pReport['nTrades_fslImmed']    += 1
        elif logicSource == 'FSLCLOSE':    pReport['nTrades_fslClose']    += 1
        elif logicSource == 'LIQUIDATION': pReport['nTrades_liquidation'] += 1
        elif logicSource == 'FORCECLEAR':  pReport['nTrades_forceClear']  += 1
        elif logicSource == 'UNKNOWN':     pReport['nTrades_unknown']     += 1
        if profit is not None:
            if   0 < profit:  pReport['nTrades_gain'] += 1
            elif profit <= 0: pReport['nTrades_loss'] += 1

        #[3]: Balances & Commitment Rate & Risk Level
        #---[3-1]: Margin Balance
        asset_mb = asset['marginBalance']
        if asset_mb is not None:
            if pReport['marginBalance_open'] is None: pReport['marginBalance_open'] = asset_mb
            if pReport['marginBalance_min'] is None or asset_mb < pReport['marginBalance_min']: pReport['marginBalance_min'] = asset_mb
            if pReport['marginBalance_max'] is None or pReport['marginBalance_max'] < asset_mb: pReport['marginBalance_max'] = asset_mb
            pReport['marginBalance_close'] = asset_mb
        #---[3-2]: Wallet Balance
        asset_wb = asset['walletBalance']
        if asset_wb is not None:
            if pReport['walletBalance_open'] is None: pReport['walletBalance_open'] = asset_wb
            if pReport['walletBalance_min'] is None or asset_wb < pReport['walletBalance_min']: pReport['walletBalance_min'] = asset_wb
            if pReport['walletBalance_max'] is None or pReport['walletBalance_max'] < asset_wb: pReport['walletBalance_max'] = asset_wb
            pReport['walletBalance_close'] = asset_wb
        #---[3-3]: Commitment Rate
        asset_cr = asset['commitmentRate']
        cr = 0 if asset_cr is None else asset_cr
        pReport['commitmentRate_min'] = min(cr, pReport['commitmentRate_min'])
        pReport['commitmentRate_max'] = max(cr, pReport['commitmentRate_max'])
        pReport['commitmentRate_close'] = cr
        #---[3-4]: Risk Level
        asset_rl = asset['riskLevel']
        rl = 0 if asset_rl is None else asset_rl
        pReport['riskLevel_min'] = min(rl, pReport['riskLevel_min'])
        pReport['riskLevel_max'] = max(rl, pReport['riskLevel_max'])
        pReport['riskLevel_close'] = rl

        #[4]: Announcement Timer Update To Force Announcement
        self.__periodicReport_lastAnnounced_ns = 0

    def __formatNewAsset(self, assetName):
        asset = {'marginBalance':                 None,
                 'walletBalance':                 None,
                 'isolatedWalletBalance':         None,
                 'isolatedPositionInitialMargin': None,
                 'crossWalletBalance':            None,
                 'openOrderInitialMargin':        None,
                 'crossPositionInitialMargin':    None,
                 'crossMaintenanceMargin':        None, 
                 'unrealizedPNL':                 None,
                 'isolatedUnrealizedPNL':         None,
                 'crossUnrealizedPNL':            None,
                 'availableBalance':              None,
                 #Positional Distribution
                 'assumedRatio':       0,
                 'allocatableBalance': 0,
                 'allocationRatio':    0.500,
                 'allocatedBalance':   0,
                 #Risk Management
                 'weightedAssumedRatio': 0,
                 'commitmentRate':       None,
                 'riskLevel':            None,
                 #Internal Management
                 '_positionSymbols':          set(),
                 '_positionSymbols_crossed':  set(),
                 '_positionSymbols_isolated': set()}
        self.__assets[assetName] = asset
    
    def __formatNewPosition(self, symbol, contractType, quoteAsset, precisions):
        asset     = self.__assets[quoteAsset]
        positions = self.__positions
        position = {'contractType':            contractType,
                    'quoteAsset':              quoteAsset,
                    'precisions':              precisions,
                    'tradeStatus':             False,
                    'reduceOnly':              False,
                    'stopTradeOnFSL':          True,
                    'stopTradeOnUnknownTrade': True,
                    'tradable':                False,
                    'currencyAnalysisCode':    None,
                    'tradeConfigurationCode':  None,
                    #Base
                    'quantity':                None,
                    'entryPrice':              None,
                    'leverage':                1,
                    'isolated':                True,
                    'isolatedWalletBalance':   None,
                    'positionInitialMargin':   None,
                    'openOrderInitialMargin':  None,
                    'maintenanceMargin':       None,
                    'currentPrice':            None,
                    'unrealizedPNL':           None,
                    'liquidationPrice':        None,
                    #Trade Control
                    'tradeControlTracker': trade_control_tracker.getInitializedTradeControlTracker(),
                    #Positional Distribution
                    'assumedRatio':        0,
                    'allocatedBalance':    0,
                    'maxAllocatedBalance': float('inf'),
                    #Risk Management
                    'weightedAssumedRatio':  None,
                    'commitmentRate':        None,
                    'riskLevel':             None,
                    'abruptClearingRecords': deque(),
                    #Server Interaction Control
                    '_tradabilityTests': {'currencyAnalysis':   False,
                                          'tradeConfiguration': False,
                                          'openOrder':          False},
                    '_marginTypeControlRequest':  None,
                    '_leverageControlRequest':    None,
                    '_linearizedAnalyses':        None,
                    '_analysisHistorySize': DEFAULT_ANALYSIS_HISTORY_SIZE,
                    '_tradeHandlers':             deque(),
                    '_tradeHandlers_genCounter':  0,
                    '_orderCreationRequest':      None,
                    '_openOrderFirstDetected_ns': None}
        positions[symbol] = position
        asset['_positionSymbols'].add(symbol)
        asset['_positionSymbols_isolated'].add(symbol)
    
    def __getMatchingOrderResult(self, functionResult, ocr, allowCanceled = False, allowOpen = False):
        if not functionResult.get('result'):
            return None
        params = ocr['orderParams']
        orderResult = functionResult.get('orderResult')
        if not isinstance(orderResult, dict):
            return None
        if (functionResult.get('localID') != self.__localID
                or functionResult.get('positionSymbol') != params['symbol']
                or orderResult.get('clientOrderId') != ocr['clientOrderID']
                or orderResult.get('side') != params['side']
                or orderResult.get('type') != params['type']):
            return None
        original = orderResult.get('originalQuantity')
        executed = orderResult.get('executedQuantity')
        price = orderResult.get('averagePrice')
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in (original, executed)):
            return None
        if original != params['quantity'] or not (0 <= executed <= original):
            return None
        if executed > 0 and (isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0):
            return None
        status = orderResult.get('status')
        if not ((status == 'FILLED' and 0 < executed == original)
                or (status == 'PARTIALLY_FILLED' and 0 < executed < original)
                or (allowCanceled and status in ('CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'))
                or (allowOpen and status == 'NEW' and executed == 0)):
            return None
        return orderResult

    def __onPositionControlResponse(self, functionResult, requestID):
        #[1]: Instances
        lID        = self.__localID
        symbol     = functionResult['positionSymbol']
        responseOn = functionResult['responseOn']
        result     = functionResult['result']
        position   = self.__positions[symbol]
        if responseOn in ('CREATEORDER', 'CANCELORDER'):
            self.__restoreUncertainOrder(functionResult, requestID)

        #[2]: Response Handling
        #---[2-1]: MarginType Update Request Response
        if responseOn == 'MARGINTYPEUPDATE':
            #[2-1-1]: Expected Check
            if position['_marginTypeControlRequest'] != requestID:
                return
            
            #[2-1-2]: Result Interpretation
            if result: #Placeholder for future expansion
                pass
            else:
                failType = functionResult['failType']
                if   failType == 'SERVERUNAVAILABLE':   pass #Placeholder for future expansion
                elif failType == 'LOCALIDNOTFOUND':     pass #Placeholder for future expansion
                elif failType == 'ACCOUNTNOTACTIVATED': pass #Placeholder for future expansion
                elif failType == 'MARGINTYPEERROR':     pass #Placeholder for future expansion
                elif failType == 'APIERROR':            pass #Placeholder for future expansion
                self.__logger(message = (f"A Margin Type Update Request Received Failure Response.\n"
                                         f" * Local ID:  {lID}\n"
                                         f" * Symbol:    {symbol}\n"
                                         f" * Fail Type: {failType}\n"
                                        ), 
                              logType = 'Update',
                              color   = 'light_yellow')

            #[2-1-3]: Flag Update
            position['_marginTypeControlRequest'] = None

        #---[2-2]: Leverage Update Request Response
        elif responseOn == 'LEVERAGEUPDATE':
            #[2-2-1]: Expected Check
            if position['_leverageControlRequest'] != requestID:
                return
            
            #[2-2-2]: Result Interpretation
            if result: #Placeholder for future expansion
                pass
            else:
                failType = functionResult['failType']
                if   failType == 'SERVERUNAVAILABLE':   pass #Placeholder for future expansion
                elif failType == 'LOCALIDNOTFOUND':     pass #Placeholder for future expansion
                elif failType == 'ACCOUNTNOTACTIVATED': pass #Placeholder for future expansion
                elif failType == 'APIERROR':            pass #Placeholder for future expansion
                self.__logger(message = (f"A Leverage Update Request Received Failure Response.\n"
                                         f" * Local ID:  {lID}\n"
                                         f" * Symbol:    {symbol}\n"
                                         f" * Fail Type: {failType}\n"
                                        ), 
                              logType = 'Update',
                              color   = 'light_yellow')

            #[2-2-3]: Flag Update
            position['_leverageControlRequest'] = None

        #---[2-3]: Order Creation Request Response
        elif responseOn == 'CREATEORDER':
            #[2-3-1]: Expected Check
            ocr = position['_orderCreationRequest']
            if ocr is None:
                return

            #[2-3-2]: Result Interpretation
            if self.__accountType == ACCOUNT_TYPE_ACTUAL and requestID is None:
                return
            if result and functionResult['orderResult']['clientOrderId'] != ocr['clientOrderID']:
                return
            if (result and ocr.get('_orderUncertain') and
                    self.__getMatchingOrderResult(functionResult, ocr, allowCanceled=True, allowOpen=True) is None):
                return
            if result and functionResult['orderResult']['status'] == 'PENDING_CANCEL':
                if requestID != ocr['dispatchID'] and requestID != ocr.get('createDispatchID'):
                    return
                if ocr.get('createDispatchID') is None:
                    ocr['createDispatchID'] = ocr['dispatchID']
                ocr['status'] = 'CANCELING'
                ocr['orderStatusPending'] = True
                return
            matchedFill = None
            if ocr.get('createDispatchID') is not None:
                matchedFill = self.__getMatchingOrderResult(functionResult = functionResult, ocr = ocr, allowCanceled = True, allowOpen = ocr.get('orderStatusPending', False))
                if result and matchedFill is None and (ocr.get('fillResult') is not None or ocr.get('orderStatusPending')):
                    return
            expectedResponse = (requestID is None or ocr['dispatchID'] == requestID
                                or (ocr.get('orderStatusPending') and requestID == ocr.get('createDispatchID')))
            if not expectedResponse:
                # A fill retains its create request ID while cancellation has its own ID.
                if (matchedFill is None or requestID is None
                        or requestID != ocr.get('createDispatchID')):
                    return
            if matchedFill is not None:
                knownExecuted = ocr['executedQuantity']
                savedFill = ocr.get('fillResult')
                if savedFill is not None:
                    knownExecuted = max(knownExecuted, savedFill['executedQuantity'])
                if (matchedFill['executedQuantity'] < knownExecuted
                        or (matchedFill['executedQuantity'] == knownExecuted
                            and matchedFill['status'] not in ('CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED')
                            and not ocr.get('orderStatusPending'))):
                    return
            if expectedResponse or matchedFill is not None:
                #[2-3-2-1]: Instances
                fr_fType   = functionResult['failType']
                if (ocr['orderParams'].get('type') == 'LIMIT' and
                        ocr['orderParams'].get('timeInForce') == 'GTX' and
                        functionResult.get('result') is False and fr_fType == 'APIERROR' and
                        type(functionResult.get('errorCode')) is int and functionResult['errorCode'] == -5022):
                    fr_fType = 'ORDERREJECTED'
                if self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
                    self.__measurementControl().response(time.time(), symbol, functionResult.get('result') is True,
                                                         fr_fType == 'ORDERREJECTED')
                fr_oResult = functionResult['orderResult']
                fr_eMsg    = functionResult['errorMessage']

                #[2-3-2-2]: Failure Logging
                if not result:
                    self.__logger(message = (f"An Order Creation Request Received Failure Response.\n"
                                             f" * Local ID:      {lID}\n"
                                             f" * Symbol:        {symbol}\n"
                                             f" * Fail Type:     {fr_fType}\n"
                                             f" * Order Result:  {fr_oResult}\n"
                                             f" * Error Message: {fr_eMsg}"
                                            ), 
                                  logType = 'Update',
                                  color   = 'light_yellow')

                #[2-3-2-3]: Status Update
                if not result:
                    ocr['status'] = 'SETTLED'
                    savedFill = ocr.get('fillResult')
                    if fr_fType == 'ORDERSTATEUNKNOWN' and savedFill is not None and ocr['executedQuantity'] < savedFill['executedQuantity']:
                        ocr['status'] = 'CANCELLED'
                        ocr['lastRequestReceived'] = True
                        return
                else:
                    or_status = fr_oResult['status']
                    if ocr.get('orderStatusPending') and or_status in ('NEW', 'PARTIALLY_FILLED'):
                        ocr['dispatchID'] = ocr['createDispatchID']
                    if (matchedFill is not None and or_status == 'PARTIALLY_FILLED'
                            and ocr['status'] in ('CANCELING', 'CANCELLED') and not ocr.get('orderStatusPending')):
                        pass # A fill update does not undo a pending or completed cancellation.
                    elif or_status in ('NEW', 'PARTIALLY_FILLED'): ocr['status'] = 'RESTING'
                    else:                                          ocr['status'] = 'SETTLED'
                    ocr['orderStatusPending'] = False

                #[2-3-2-4]: Result Recording & Flag Update
                requestResult = {'resultReceivalTime': time.time(), 
                                 'requestType':        'CREATE',
                                 'result':             result,
                                 'failType':           fr_fType,
                                 'orderResult':        fr_oResult,
                                 'errorMessage':       fr_eMsg}
                ocr['results'].append(requestResult)
                self.__observeOrderResponse(ocr, symbol, 'create', result, fr_fType, functionResult.get('errorCode'))
                if result and ocr.pop('_orderUncertain', False) and self.__diagnostics.enabled():
                    self.__diagnostics.recover('order_state_uncertain', trace=ocr.get('_diagnosticTrace'), symbol=symbol)
                if matchedFill is not None:
                    ocr['fillResult'] = matchedFill.copy()
                ocr['lastRequestReceived'] = True

        #---[2-4]: Order Cancellation Request Response
        elif responseOn == 'CANCELORDER':
            #[2-4-1]: Expected Check
            ocr = position['_orderCreationRequest']
            if ocr is None:
                return
            if self.__accountType == ACCOUNT_TYPE_ACTUAL and requestID is None:
                return
            if requestID is not None and ocr['dispatchID'] != requestID:
                return

            if result and functionResult['orderResult']['clientOrderId'] != ocr['clientOrderID']:
                return
            cancelResult = self.__getMatchingOrderResult(functionResult = functionResult, ocr = ocr, allowCanceled = True) if result else None
            if result and cancelResult is None:
                return
            if not result and functionResult['failType'] == 'ORDERSTATUSPENDING':
                ocr['orderStatusPending'] = True
                return
            if not result:
                ocr['_cancelRetryAfter'] = time.time()
                ocr['_cancelRetryQuantity'] = position['quantity']
                if functionResult['failType'] in ('ORDERNOTFOUND', 'ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID'):
                    ocr['_cancelRetryBlocked'] = True

            #[2-4-2]: Failure Logging
            if not result:
                self.__logger(message = (f"An Order Cancellation Request Received Failure Response.\n"
                                         f" * Local ID:      {lID}\n"
                                         f" * Symbol:        {symbol}\n"
                                         f" * Fail Type:     {functionResult['failType']}\n"
                                         f" * Error Message: {functionResult['errorMessage']}"), 
                              logType = 'Update',
                              color   = 'light_yellow')

            #[2-4-3]: Status Update
            matchedFill = ocr.get('fillResult')
            if matchedFill is not None:
                # Do not replace an authoritative fill with a late cancellation failure or stale snapshot.
                if result and cancelResult['executedQuantity'] < matchedFill['executedQuantity']:
                    return
            if (result and self.__accountType == ACCOUNT_TYPE_ACTUAL
                    and functionResult.get('closedCreateRequestID') is not None
                    and functionResult['closedCreateRequestID'] == ocr.get('createDispatchID')):
                self.__ipcA.cancelFAR(functionResult['closedCreateRequestID'])
            if matchedFill is not None:
                if matchedFill['executedQuantity'] == matchedFill['originalQuantity']:
                    return
                if result:
                    ocr['fillResult'] = cancelResult.copy()
            if result:
                if functionResult['orderResult']['status'] == 'FILLED': ocr['status'] = 'SETTLED'
                else:                                                   ocr['status'] = 'CANCELLED'
            else:
                if functionResult['failType'] in ('ORDERNOTFOUND', 'ORDERSTATEUNKNOWN'): ocr['status'] = 'CANCELLED'
                else:                                             ocr['status'] = 'RESTING'

            if matchedFill is not None and not result and ocr['executedQuantity'] < matchedFill['executedQuantity']:
                # Keep the unrecorded partial fill as the result consumed by the account update.
                ocr['lastRequestReceived'] = True
                return

            #[2-4-4]: Result Recording & Flag Update
            requestResult = {'resultReceivalTime': time.time(), 
                             'requestType':        'CANCEL',
                             'result':             result,
                             'failType':           functionResult['failType'],
                             'orderResult':        functionResult['orderResult'],
                             'errorMessage':       functionResult['errorMessage']}
            ocr['results'].append(requestResult)
            self.__observeOrderResponse(ocr, symbol, 'cancel', result, functionResult['failType'], functionResult.get('errorCode'))
            ocr['lastRequestReceived'] = True

    def __observeOrderResponse(self, ocr, symbol, stage, accepted, reason, errorCode=None):
        if not self.__diagnostics.enabled():
            return
        trace = self.__orderDiagnosticTrace(ocr, symbol)
        tags = dict(trace=trace, symbol=symbol, stage=stage, reason='accepted' if accepted else reason)
        if not accepted and type(errorCode) is int and errorCode == -5022:
            tags['code'] = 'GTX_REJECTED'
        attempt = ocr.get('_cancelAttempts', 1) if stage == 'cancel' else ocr['nAttempts']
        if self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement' and ocr.get('logicSource') == 'CLEAR':
            attempt = self.__measurementControl().clear_attempts.get(symbol, attempt)
            episode = getattr(self, '_Account__measurementClearDiagnostics', {}).get(symbol)
            if episode is not None:
                episode['after'] = time.time()
        self.__diagnostics.observe('order_response', attempt, **tags)
        started = ocr.get('_requestSentByStage_ns', {}).pop(stage, None)
        if started is not None:
            self.__diagnostics.observe('order_response_ms', (time.perf_counter_ns()-started)/1e6,
                                trace=trace, symbol=symbol, stage=stage)
        if accepted:
            failed = ocr.get('_diagnosticRequestFailures', set())
            if stage in failed:
                failed.remove(stage)
                self.__diagnostics.recover('order_request_failed', **tags)
        else:
            failed = ocr.setdefault('_diagnosticRequestFailures', set())
            if stage not in failed:
                failed.add(stage)
                self.__diagnostics.incident('order_request_failed', **tags)

    def __orderDiagnosticTrace(self, ocr, symbol):
        trace = ocr.get('_diagnosticTrace')
        if trace is None:
            trace = ocr['_diagnosticTrace'] = self.__diagnostics.trace_id(symbol, ocr['clientOrderID'], self.__localID)
        return trace

    def __saveClearSafety(self, symbol):
        self.__accountStorage.queueWrite(functionID='editAccountData', functionParams={'updates': [
            ((self.__localID, 'positions', symbol, 'tradeControlTracker'),
             trade_control_tracker.copyTradeControlTracker(self.__positions[symbol]['tradeControlTracker']))]})

    def __trackClearSafety(self, symbol, ocr, *, pending, uncertain=False, incomplete=False, reason=None):
        if self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
            return {}
        tracker = self.__positions[symbol]['tradeControlTracker']
        previous = tracker.get('clearSafety', {})
        state = dict(previous, trace=self.__orderDiagnosticTrace(ocr, symbol), attempts=ocr['nAttempts'],
                     pending=pending, uncertain=uncertain,
                     requestFailures=sorted(ocr.get('_diagnosticRequestFailures', ())),
                     after=ocr['results'][-1].get('resultReceivalTime', time.time()) if ocr['results'] else time.time())
        if incomplete:
            state['incomplete'] = True
        if reason is not None:
            state['reason'] = reason
        if state != previous:
            tracker['clearSafety'] = state
            self.__saveClearSafety(symbol)
        return tracker['clearSafety']

    def __recoverClearSafety(self, symbol, quantity):
        position = self.__positions[symbol]
        state = position.get('tradeControlTracker', {}).get('clearSafety')
        if state is None:
            return False
        snapshot = getattr(self, '_Account__orderSnapshot', None)
        manual = self.__manualSettlementConfirmed(symbol, quantity)
        confirmedFlat = (quantity == 0 and not state.get('pending') and not state.get('uncertain')
                         and position['_orderCreationRequest'] is None
                         and position.get('_uncertainOrder') is None and snapshot is not None
                         and self.__freshSnapshot(time.time(), snapshot['started'], snapshot['completed'], state['after'])
                         and snapshot['quantities'].get(symbol) == 0)
        if not (manual or confirmedFlat):
            return False
        position['tradeControlTracker'].pop('clearSafety')
        self.__saveClearSafety(symbol)
        if self.__diagnostics.enabled():
            tags = dict(trace=state['trace'], symbol=symbol, stage='clear',
                        reason='manual_settlement' if manual else 'confirmed_flat')
            if state.get('incomplete'):
                self.__diagnostics.recover('clear_incomplete', **tags)
            if state.get('retryLimit'):
                self.__diagnostics.recover('order_retry_limit', **tags)
            if state.get('uncertain'):
                self.__diagnostics.recover('order_state_uncertain', trace=state['trace'], symbol=symbol)
            for stage in state.get('requestFailures', ()):
                self.__diagnostics.recover('order_request_failed', **dict(tags, stage=stage))
        return True

    def __manualSettlementConfirmed(self, symbol, quantity):
        control = getattr(self, '_Account__accountControlRequest', None)
        snapshot = getattr(self, '_Account__orderSnapshot', None)
        return (control is not None and control.get('stage') == 'SETTLING' and
                control.get('confirmedCancellationAt') is not None and snapshot is not None and
                self.__freshSnapshot(time.time(), snapshot['started'], snapshot['completed'], control['confirmedCancellationAt'])
                and snapshot['quantities'].get(symbol) == quantity)

    def __restoreUncertainOrder(self, response, requestID):
        position = self.__positions[response['positionSymbol']]
        ocr = position.get('_uncertainOrder')
        if ocr is None or position['_orderCreationRequest'] is not None or response.get('result') is not True:
            return False
        if requestID not in (ocr.get('dispatchID'), ocr.get('createDispatchID')) or (
                self.__accountType == ACCOUNT_TYPE_ACTUAL and requestID is None):
            return False
        matched = self.__getMatchingOrderResult(response, ocr, allowCanceled=True, allowOpen=True)
        if matched is None or (response['responseOn'] == 'CANCELORDER' and
                matched['status'] not in ('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED')):
            return False
        position['_orderCreationRequest'] = position.pop('_uncertainOrder')
        ocr.pop('_orderUncertain', None)
        if self.__diagnostics.enabled():
            self.__diagnostics.recover('order_state_uncertain', trace=ocr.get('_diagnosticTrace'), symbol=response['positionSymbol'])
        return True

    def __settleUncertainOrder(self, symbol, quantity):
        position = self.__positions[symbol]
        ocr = position.get('_uncertainOrder')
        if ocr is None or not self.__manualSettlementConfirmed(symbol, quantity):
            return False
        position.pop('_uncertainOrder')
        if self.__diagnostics.enabled():
            self.__diagnostics.recover('order_state_uncertain', trace=ocr.get('_diagnosticTrace'), symbol=symbol)
        return True

    def __allocateBalance(self, symbol, apply):
        #[1]: Instances
        position   = self.__positions[symbol]
        asset      = self.__assets[position['quoteAsset']]
        qPrecision = position['precisions']['quote']

        #[2]: Position Check
        if 0 < position['allocatedBalance']:
            return position['allocatedBalance']

        #[3]: Balance Allocation
        allocatable_balance_remaining = asset['allocatableBalance'] - asset['allocatedBalance']
        allocated_balance_expected    = asset['allocatableBalance'] * position['assumedRatio']
        allocated_balance_maximum     = position['maxAllocatedBalance']
        allocated_balance = round(max(0.0, min(allocatable_balance_remaining, allocated_balance_expected, allocated_balance_maximum)), qPrecision)
        
        #[4]: Apply
        if apply:
            asset['allocatedBalance']    = round(asset['allocatedBalance'] + allocated_balance, qPrecision)
            position['allocatedBalance'] = allocated_balance

        #[5]: Return Allocated Balance
        return allocated_balance

    def __releaseAllocatedBalance(self, symbol):
        #[1]: Instances
        position   = self.__positions[symbol]
        asset      = self.__assets[position['quoteAsset']]
        qPrecision = position['precisions']['quote']

        #[2]: Allocated Balance Release
        asset['allocatedBalance']    = round(asset['allocatedBalance'] - position['allocatedBalance'], qPrecision)
        position['allocatedBalance'] = 0

    def __checkPositionTradability(self, symbol):
        #[1]: Instances
        iID      = self.__localID
        position = self.__positions[symbol]
        tTests = position['_tradabilityTests']
        caCode = position['currencyAnalysisCode']
        tcCode = position['tradeConfigurationCode']
        ooim   = position['openOrderInitialMargin']
        ocr    = position['_orderCreationRequest']

        #[2]: Currency Analysis
        tTests['currencyAnalysis'] = self.__currencyAnalyses.isAttached(code = caCode, accountID = iID)

        #[3]: Trade Configuration
        tc = self.__tradeConfigurations_loaded.get(tcCode, None)
        if tc is None:
            tTests['tradeConfiguration'] = False
        else:
            tTest_attached = self.__tradeConfigurations.isAttached(code = tcCode, accountID = iID)
            tTest_mType    = (position['isolated'] == tc['isolated'])
            tTest_leverage = (position['leverage'] == tc['leverage'])
            tTests['tradeConfiguration'] = (tTest_attached and tTest_mType and tTest_leverage)

        #[4]: Open Order
        if ocr is not None or ooim == 0.0:
            position['_openOrderFirstDetected_ns'] = None
            tTests['openOrder'] = True
        elif ooim is None:
            tTests['openOrder'] = False
        else:
            t_current_ns = time.perf_counter_ns()
            if position['_openOrderFirstDetected_ns'] is None:
                position['_openOrderFirstDetected_ns'] = t_current_ns
            tTests['openOrder'] = (t_current_ns-position['_openOrderFirstDetected_ns'] < _TRADE_OPENORDERDETECTIONTHRESHOLD_NS)

        #[5]: Tradable Update
        position['tradable'] = all(test for test in tTests.values())

        #[6]: Trade Status Update
        if not position['tradable'] and position['quantity'] is not None:
            position['tradeStatus'] = False
    
    def __requestMarginTypeAndLeverageUpdate(self, symbol):
        control = self.__accountControlRequest
        if control is not None and control['operation'] in ('DEACTIVATEACCOUNT', 'REMOVEACCOUNT'):
            return
        #[1]: Instances
        iID      = self.__localID
        aType    = self.__accountType
        vs       = self.__virtualServer
        position = self.__positions[symbol]
        tc       = self.__tradeConfigurations_loaded.get(position['tradeConfigurationCode'], None)
        func_sendFAR = self.__ipcA.sendFAR
        
        #[2]: Tradability & TC Check
        if position['_tradabilityTests']['tradeConfiguration'] or tc is None:
            return

        #[3]: Status Check
        if self.__status != ACCOUNT_STATUS_ACTIVE:
            return

        #[4]: Open Order Check
        if position['openOrderInitialMargin'] != 0.0:
            return

        #[5]: Quantity Test
        if position['quantity']:
            return
        
        #[6]: Updates Request
        #---[6-1]: Margin Type
        if position['isolated'] != tc['isolated'] and position['_marginTypeControlRequest'] is None:
            #[6-1-1]: New Margin Type
            if tc['isolated']: newMarginType = 'ISOLATED'
            else:              newMarginType = 'CROSSED'

            #[6-1-2]: Virtual Type
            if aType == ACCOUNT_TYPE_VIRTUAL: 
                rID = vs.updateMarginType(localID    = iID,
                                          symbol     = symbol,
                                          marginType = newMarginType)

            #[6-1-3]: Actual Type
            elif aType == ACCOUNT_TYPE_ACTUAL:  
                rID = func_sendFAR(targetProcess  = 'BINANCEAPI', 
                                   functionID     = 'setPositionMarginType', 
                                   functionParams = {'localID':        iID, 
                                                     'positionSymbol': symbol, 
                                                     'newMarginType':  newMarginType}, 
                                   farrHandler    = self.__farr_onPositionControlResponse)

            #[6-1-4]: Flag Raise
            position['_marginTypeControlRequest'] = rID

        #---[6-2]: Leverage
        if position['leverage'] != tc['leverage'] and position['_leverageControlRequest'] is None: 
            #[6-2-1]: Virtual Type
            if aType == ACCOUNT_TYPE_VIRTUAL: 
                rID = vs.updateLeverage(localID  = iID,
                                        symbol   = symbol,
                                        leverage = tc['leverage'])

            #[6-2-2]: Actual Type
            elif aType == ACCOUNT_TYPE_ACTUAL:  
                rID = func_sendFAR(targetProcess  = 'BINANCEAPI', 
                                   functionID     = 'setPositionLeverage', 
                                   functionParams = {'localID':        iID, 
                                               'positionSymbol': symbol, 
                                               'newLeverage':    tc['leverage']}, 
                             farrHandler    = self.__farr_onPositionControlResponse)
                
            #[6-2-3]: Flag Raise
            position['_leverageControlRequest'] = rID
    




    #<Currency Analysis>
    def __registerPositionToCurrencyAnalysis(self, symbol, currencyAnalysisCode, announce = True):
        #[1]: Instances
        lID      = self.__localID
        position = self.__positions[symbol]
        caCode   = currencyAnalysisCode
        cas      = self.__currencyAnalyses

        #[2]: Unregister Position From Currency Analysis
        if position['currencyAnalysisCode'] != caCode:
            self.__unregisterPositionFromCurrencyAnalysis(symbol = symbol)

        #[3]: Currency Analysis Check & Update
        cas.attachAccount(code = caCode, accountID = lID, receiver = self.onAnalysisGeneration,
                          analysisHistorySize = position.get('_analysisHistorySize', DEFAULT_ANALYSIS_HISTORY_SIZE))
        if not cas.isAttached(code = caCode, accountID = lID):
            return

        #[4]: Position Update
        position['currencyAnalysisCode'] = caCode
        position['_linearizedAnalyses']  = None
    
    def __unregisterPositionFromCurrencyAnalysis(self, symbol):
        #[1]: Instances
        lID      = self.__localID
        position = self.__positions[symbol]
        caCode   = position['currencyAnalysisCode']
        cas      = self.__currencyAnalyses

        #[2]: Currency Analysis Update
        if caCode is None:
            return
        cas.detachAccount(code = caCode, accountID = lID)
        
        #[3]: Position Update
        position['currencyAnalysisCode'] = None
        position['_linearizedAnalyses']  = None





    #<Trade Configuration>
    def __registerPositionTradeConfiguration(self, symbol, tradeConfigurationCode, updateCurrencyAnalysis = True):
        #[1]: Instances
        lID          = self.__localID
        position     = self.__positions[symbol]
        tcCode       = tradeConfigurationCode
        tcs          = self.__tradeConfigurations
        tcs_attached = self.__tradeConfigurations_attached

        #[2]: Unregister Position Trade Configuration
        if position['tradeConfigurationCode'] != tcCode and position.get('_tradeHandlers'):
            tradeHandlers = position['_tradeHandlers']
            retained = [handler for handler in tradeHandlers
                        if (handler['id'] is None or handler['type'] == 'CANCEL' or
                            handler.get('tradeConfigurationCode', position['tradeConfigurationCode']) != position['tradeConfigurationCode'])]
            tradeHandlers.clear()
            tradeHandlers.extend(retained)
        self.__unregisterPositionTradeConfiguration(symbol = symbol, updateAnalysisHistorySize = False)

        #[3]: Trade Configuration Check & Update
        loaded = self.__loadTradeConfiguration(tradeConfigurationCode = tcCode)
        if loaded:
            tcs.attachAccount(code = tcCode, accountID = lID)
            tcs_attached[tcCode].add(symbol)

        #[4]: Position Update
        position['tradeConfigurationCode'] = tcCode
        position['_linearizedAnalyses']    = None
        self.__updatePositionAnalysisHistorySize(symbol, updateCurrencyAnalysis)
    
    def __unregisterPositionTradeConfiguration(self, symbol, updateAnalysisHistorySize = True):
        #[1]: Instances
        lID          = self.__localID
        position     = self.__positions[symbol]
        tcCode       = position['tradeConfigurationCode']
        tcs          = self.__tradeConfigurations
        tcs_loaded   = self.__tradeConfigurations_loaded
        tcs_attached = self.__tradeConfigurations_attached

        #[2]: Trade Configuration Update
        if tcCode is None:
            return
        tc_attached = tcs_attached.get(tcCode)
        if tc_attached is not None and symbol in tc_attached:
            tc_attached.remove(symbol)
            if not tc_attached:
                tcs.detachAccount(code = tcCode, accountID = lID)
                del tcs_loaded[tcCode]
                del tcs_attached[tcCode]

        #[3]: Position Update
        position['tradeConfigurationCode'] = None
        position['_linearizedAnalyses']    = None
        if updateAnalysisHistorySize:
            self.__updatePositionAnalysisHistorySize(symbol)

    def __updatePositionAnalysisHistorySize(self, symbol, updateCurrencyAnalysis = True):
        position = self.__positions[symbol]
        configuration = self.__tradeConfigurations_loaded.get(position['tradeConfigurationCode'])
        count = getAnalysisHistorySize(configuration)
        position['_analysisHistorySize'] = count
        if updateCurrencyAnalysis:
            self.__currencyAnalyses.updateAccountAnalysisHistorySize(position['currencyAnalysisCode'], self.__localID, count)
    
    def __loadTradeConfiguration(self, tradeConfigurationCode):
        #[1]: Instances
        tcCode = tradeConfigurationCode
        tcs          = self.__tradeConfigurations
        tcs_loaded   = self.__tradeConfigurations_loaded
        tcs_attached = self.__tradeConfigurations_attached

        #[2]: Loaded Check
        if tcCode in tcs_loaded:
            return True

        #[3]: TC Load
        tc = tcs.getConfiguration(code = tcCode)
        if tc is None:
            return False
        tcs_loaded[tcCode]   = tc
        tcs_attached[tcCode] = set()

        #[4]: Result Return
        return True





    #<Trade Processing>
    def __paperTimingEnabled(self):
        # Preserve the historical opt-in log when common diagnostics is off.
        return self.__diagnostics.enabled() or self.__legacyPaperTimingEnabled()

    def __legacyPaperTimingEnabled(self):
        return (getattr(self, '_Account__localID', None) in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03') and
                getattr(self, '_Account__accountType', None) == ACCOUNT_TYPE_VIRTUAL and
                getattr(self, '_Account__tmConfig', {}).get('print_Warning', False))

    def __processMeasurementControl(self):
        positions = self.__positions
        if not self.__measurementConfigured():
            guard = getattr(self, '_Account__measurementGuard', None)
            if guard is not None:
                guard.armed = False
                guard.origin = None
            return
        if self.__measurementConfigured():
            guard = self.__measurementControl()
            guard.observe(time.time(), self.__assets.get('USDT', {}).get('marginBalance'),
                          self.__positions, getattr(self, '_Account__measurementCompletedAt', None))
            if guard.uncertain:
                for measurementSymbol in ('XRPUSDT', 'RKLBUSDT'):
                    queue = positions[measurementSymbol]['_tradeHandlers']
                    retained = [h for h in queue if h.get('strategyID') != 'two_symbol_measurement']
                    queue.clear()
                    queue.extend(retained)
                return
            if guard.halted or any(time.time()-started >= 180 for started in guard.started.values()):
                for measurementSymbol in ('XRPUSDT', 'RKLBUSDT'):
                    if not guard.halted and time.time()-guard.started.get(measurementSymbol, time.time()) < 180:
                        continue
                    p = positions[measurementSymbol]
                    queue = p['_tradeHandlers']
                    retained = [h for h in queue if h.get('strategyID') != 'two_symbol_measurement']
                    queue.clear()
                    queue.extend(retained)
                    control = guard.snapshot(time.time(), time.time(), measurementSymbol,
                                             positions, True)
                    ocr = p['_orderCreationRequest']
                    action = None
                    if (ocr is not None and ocr.get('strategyID') == 'two_symbol_measurement'
                            and ocr.get('logicSource') == 'ENTRY'):
                        action, side = 'CANCEL', ocr['orderParams']['side']
                    elif control['state_known'] and ocr is None and p.get('quantity') and measurementSymbol in guard.owned:
                        action = 'CLEAR'
                        side = 'SELL' if p['quantity'] > 0 else 'BUY'
                    if action is not None:
                        queue.append({'type': action, 'side': side, 'tefVal': 1,
                            'sizeType': 'QUANTITY', 'sizeValue': 1, 'orderType': 'MARKET',
                            'price': None, 'reduceOnly': action == 'CLEAR',
                            'expiration': time.time()+5, 'strategyID': 'two_symbol_measurement',
                            'tradeConfigurationCode': p['tradeConfigurationCode'],
                            'timestamp': time.time(), 'id': p['_tradeHandlers_genCounter'],
                            'generationTime_ns': time.time_ns(), 'suspendedTime_ns': 0})
                        p['_tradeHandlers_genCounter'] += 1

    def __measurementControl(self):
        if not hasattr(self, '_Account__measurementGuard'):
            from live.core.trading.accounts.measurement_control import MeasurementControl
            self.__measurementGuard = MeasurementControl()
        return self.__measurementGuard

    def __measurementPaperEnabled(self):
        return (getattr(self, '_Account__accountType', None) == 'VIRTUAL' and
                getattr(self, '_Account__localID', None) == 'ATM_PAPER_04')

    def __measurementConfigured(self):
        if (getattr(self, '_Account__accountType', None) == 'VIRTUAL' and
                not self.__measurementPaperEnabled()):
            return False
        for symbol in ('XRPUSDT', 'RKLBUSDT'):
            position = getattr(self, '_Account__positions', {}).get(symbol, {})
            tc = getattr(self, '_Account__tradeConfigurations_loaded', {}).get(position.get('tradeConfigurationCode'), {})
            if tc.get('strategyParams', {}).get('virtualOnly') is True and not self.__measurementPaperEnabled():
                return False
            if (tc.get('strategyType') != 'two_symbol_measurement' or
                    tc.get('strategyParams', {}).get('enabled') is not True or
                    position.get('maxAllocatedBalance') != 10 or tc.get('leverage') != 1 or
                    type(tc.get('isolated')) is not bool):
                return False
        return True

    def getTwoSymbolMeasurementStatus(self):
        return self.__measurementControl().status()

    def __handleAnalysisResults(self):
        #[1]: Instances
        currencies = self.__currencies
        positions  = self.__positions
        func_hAR   = self.__handleAnalysisResult
        paperTiming = self.__paperTimingEnabled()
        if paperTiming:
            started_ns = time.perf_counter_ns()
            queueBefore = sum(len(position.get('_linearizedAnalyses') or ()) for position in positions.values())
            resultsProcessed = symbolsProcessed = 0
            slowestSymbol = None
            slowestElapsed_ns = slowestResults = 0

        #[2]: Positions Processing
        for symbol, position in positions.items():
            #[2-1]: Current Price Check
            if position['currentPrice'] is None:
                if paperTiming and position.get('_linearizedAnalyses'):
                    pending = position['_linearizedAnalyses']
                    paper_timing.skip(self.__localID, symbol, pending[0]['OPENTIME'], 'missing_price', count=len(pending),
                                      closePrice=pending[0].get('KLINE_CLOSEPRICE'))
                continue

            #[2-2]: Server Data Check
            currency = currencies.get(symbol, None)
            if currency is None or currency['info_server'] is None:
                if paperTiming and position.get('_linearizedAnalyses'):
                    pending = position['_linearizedAnalyses']
                    paper_timing.skip(self.__localID, symbol, pending[0]['OPENTIME'], 'missing_server_input', count=len(pending),
                                      currentPrice=position['currentPrice'], closePrice=pending[0].get('KLINE_CLOSEPRICE'))
                continue

            #[2-3]: Analysis Handling
            las = position['_linearizedAnalyses']
            if paperTiming:
                symbolStarted_ns = time.perf_counter_ns() if las else 0
                symbolResults = 0
            while las:
                analysis = las.popleft()
                if paperTiming:
                    self.__paperDecisionTiming = paper_timing.take(self.__localID, symbol, analysis)
                    try:
                        func_hAR(symbol = symbol, linearizedAnalysis = analysis)
                    finally:
                        self.__paperDecisionTiming = None
                else:
                    func_hAR(symbol = symbol, linearizedAnalysis = analysis)
                if paperTiming:
                    symbolResults += 1
            if paperTiming and symbolResults:
                symbolElapsed_ns = time.perf_counter_ns()-symbolStarted_ns
                resultsProcessed += symbolResults
                symbolsProcessed += 1
                if slowestElapsed_ns < symbolElapsed_ns:
                    slowestSymbol, slowestElapsed_ns, slowestResults = symbol, symbolElapsed_ns, symbolResults
        if paperTiming:
            elapsed_ns = time.perf_counter_ns()-started_ns
            if self.__diagnostics.enabled():
                worker = 'a'+self.__diagnostics.trace_id('account', self.__localID)
                self.__diagnostics.observe('account_analysis_processing_ms', elapsed_ns/1e6, worker=worker)
                self.__diagnostics.observe('account_analysis_queue_depth', queueBefore, worker=worker)
                if 250000000 <= elapsed_ns:
                    paper_timing.slow(self.__localID, 'account_analysis_processing', elapsed_ns, queueBefore,
                                      sum(len(p.get('_linearizedAnalyses') or ()) for p in positions.values()),
                                      resultsProcessed, symbol=slowestSymbol, max_ns=slowestElapsed_ns)
            if 250000000 <= elapsed_ns and self.__legacyPaperTimingEnabled():
                queueAfter = sum(len(position.get('_linearizedAnalyses') or ()) for position in positions.values())
                self.__logger(message = (f"Paper Test Analysis Result Processing Was Slow.\n"
                                         f" * Local ID:             {self.__localID}\n"
                                         f" * Results Processed:    {resultsProcessed}\n"
                                         f" * Symbols Processed:    {symbolsProcessed}\n"
                                         f" * Queue Depth Before:   {queueBefore}\n"
                                         f" * Queue Depth After:    {queueAfter}\n"
                                         f" * Elapsed [ms]:         {elapsed_ns/1e6:.3f}\n"
                                         f" * Slowest Symbol:       {slowestSymbol}\n"
                                         f" * Slowest Results:      {slowestResults}\n"
                                         f" * Slowest Elapsed [ms]: {slowestElapsed_ns/1e6:.3f}"),
                              logType = 'Warning', color = 'light_yellow')
            if self.__localID == 'ATM_PAPER_03' and 0 < resultsProcessed and self.__legacyPaperTimingEnabled():
                self.__logger(message = (f"Paper Test Analysis Result Timing. Local ID: {self.__localID} "
                                         f"Results: {resultsProcessed} Queue Before: {queueBefore} "
                                         f"Elapsed [ms]: {elapsed_ns/1e6:.3f} Slowest Elapsed [ms]: {slowestElapsed_ns/1e6:.3f}"),
                              logType = 'Update', color = 'light_blue')
    
    def __handleAnalysisResult(self, symbol, linearizedAnalysis):
        #[1]: Instances
        lID       = self.__localID
        position  = self.__positions[symbol]
        tc        = self.__tradeConfigurations_loaded.get(position['tradeConfigurationCode'], None)
        tcTracker = position['tradeControlTracker']
        la        = linearizedAnalysis
        func_gnitt = auxiliaries.getNextIntervalTickTimestamp

        #[2]: Trade Configuraion Check
        if tc is None: 
            if self.__paperTimingEnabled():
                paper_timing.skip(lID, symbol, la['OPENTIME'], 'missing_configuration',
                                  currentPrice=position['currentPrice'], closePrice=la.get('KLINE_CLOSEPRICE'))
            return

        #[3]: Analysis Result Expiration Check (Whether this was historical / current)
        la_cp           = la['KLINE_CLOSEPRICE']
        priceExpired    = la_cp is None or _TRADE_ANALYSISHANDLINGFILTER_KLINECLOSEPRICE <= abs(position['currentPrice']/la_cp-1)
        t_current_s     = time.time()
        la_openTime     = la['OPENTIME']
        tsInterval_prev = func_gnitt(intervalID = KLINTERVAL, timestamp = t_current_s, nTicks = -1)
        tsInterval_this = func_gnitt(intervalID = KLINTERVAL, timestamp = t_current_s, nTicks =  0)
        tsInterval_next = func_gnitt(intervalID = KLINTERVAL, timestamp = t_current_s, nTicks =  1)
        ar_expired = priceExpired or la_openTime not in (tsInterval_prev, tsInterval_this, tsInterval_next)
        if ar_expired and self.__paperTimingEnabled():
            details = {'delay_ms': (t_current_s-la_openTime-KLINTERVAL_S)*1000,
                       'currentPrice': position['currentPrice'], 'closePrice': la_cp}
            if la_cp is None:
                paper_timing.skip(lID, symbol, la_openTime, 'expired_missing_close', **details)
            elif priceExpired:
                paper_timing.skip(lID, symbol, la_openTime, 'expired_price',
                                  deviation=abs(position['currentPrice']/la_cp-1), **details)
            if la_openTime not in (tsInterval_prev, tsInterval_this, tsInterval_next):
                paper_timing.skip(lID, symbol, la_openTime, 'expired_time', **details)

        if tc.get('strategyType') == 'two_symbol_measurement':
            # Historical catch-up cannot create an executable handler and must
            # not reserve the current measurement slot.
            if ar_expired:
                return
            states = tcTracker.setdefault('strategyState', {})
            measurementState = states.setdefault('two_symbol_measurement', {})
            measurementGuard = self.__measurementControl()
            measurementSnapshot = measurementGuard.snapshot(
                time.time(), la_openTime, symbol, self.__positions, self.__measurementConfigured())
            measurementGuard.release_entry_reservation(measurementState, measurementSnapshot)
            measurementState['_measurement_control'] = measurementSnapshot

        #[4]: Strategy Evaluation
        checkpoint = getattr(self, '_Account__paperDecisionTiming', None) if not ar_expired else None
        diagnosticTiming = self.__diagnostics.enabled()
        diagnosticTrace = None
        diagnosticWorker = 'a'+self.__diagnostics.trace_id('account', lID) if diagnosticTiming else None
        if diagnosticTiming:
            diagnosticTrace = (checkpoint[0][4] if checkpoint is not None else
                               self.__diagnostics.trace_id(symbol, la_openTime, position.get('currencyAnalysisCode')))
        strategyStarted_ns = time.perf_counter_ns() if checkpoint is not None or diagnosticTiming else None
        try:
            tradeHandlers = strategy.evaluateTradingDecision(symbol        = symbol,
                                                              timestamp     = la_openTime,
                                                              analysis      = la,
                                                              assets        = self.__assets,
                                                              positions     = self.__positions,
                                                              configuration = tc,
                                                              tracker       = tcTracker,
                                                              expired       = ar_expired)
            strategyEnded_ns = time.perf_counter_ns() if checkpoint is not None or diagnosticTiming else None
            if checkpoint is not None:
                paper_timing.decision(checkpoint, strategyStarted_ns, strategyEnded_ns)
            if diagnosticTiming:
                if position.pop('_diagnosticStrategyFailed', False):
                    self.__diagnostics.recover('strategy_evaluation_failed', symbol=symbol)
                elapsed_ms = (strategyEnded_ns-strategyStarted_ns)/1e6
                self.__diagnostics.observe('strategy_evaluation_ms', elapsed_ms,
                                    trace=diagnosticTrace, symbol=symbol,
                                    worker=diagnosticWorker, code=tc.get('strategyType'), stage='expired' if ar_expired else 'current')
                if elapsed_ms >= 250:
                    self.__diagnostics.observe('strategy_evaluation_slow', worker=diagnosticWorker, symbol=symbol, code=tc.get('strategyType'))
                    self.__diagnostics.evidence('strategy_evaluation_slow', trace=diagnosticTrace, worker=diagnosticWorker,
                                                symbol=symbol, openTime=la_openTime, elapsed_ms=elapsed_ms)
        except Exception as e:
            if diagnosticTiming:
                self.__diagnostics.observe('strategy_evaluation_error', worker=diagnosticWorker, symbol=symbol, reason=type(e).__name__)
                if not position.get('_diagnosticStrategyFailed'):
                    position['_diagnosticStrategyFailed'] = True
                    self.__diagnostics.incident('strategy_evaluation_failed', symbol=symbol)
            self.__logger(message = (f"An Unexpected Error Occurred During Strategy Evaluation. User Attention Strongly Advised.\n"
                                     f" * Local ID:            {lID}\n"
                                     f" * Position Symbol:     {symbol}\n"
                                     f" * Linearized Analysis: {la}\n"
                                     f" * Time:                {time.time()}\n"
                                     f" * Error:               {e}\n"
                                     f" * Detailed Trace:      {traceback.format_exc()}"),
                          logType = 'Error',
                          color   = 'light_red')
            return

        if not hasattr(self, '_Account__strategyEvaluations'):
            self.__strategyEvaluations = dict()
        self.__strategyEvaluations.pop(symbol, None)
        self.__strategyEvaluations[symbol] = {'configuration': position['tradeConfigurationCode'],
                                              'timestamp': la_openTime, 'evaluatedAt': time.time()}
        if ar_expired:
            self.__strategyEvaluations[symbol]['expired'] = True
        if not hasattr(self, '_Account__strategyHandlerCounts'):
            self.__strategyHandlerCounts = dict()
        self.__strategyHandlerCounts.pop(symbol, None)
        self.__strategyHandlerCounts[symbol] = len(tradeHandlers) if isinstance(tradeHandlers, (list, tuple)) else None
        if len(self.__strategyHandlerCounts) > 4096:
            self.__strategyHandlerCounts.pop(next(iter(self.__strategyHandlerCounts)))
        if len(self.__strategyEvaluations) > 4096:
            self.__strategyEvaluations.pop(next(iter(self.__strategyEvaluations)))

        if (not ar_expired and getattr(self, '_Account__accountType', None) == ACCOUNT_TYPE_VIRTUAL and
            lID in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')):
            if not hasattr(self, '_Account__paperStrategyEvaluations'):
                self.__paperStrategyEvaluations = dict()
            self.__paperStrategyEvaluations[symbol] = self.__strategyEvaluations[symbol]
            if len(self.__paperStrategyEvaluations) > 4096:
                self.__paperStrategyEvaluations.pop(next(iter(self.__paperStrategyEvaluations)))

        #[5]: Control Tracker Persistence
        #---[5-2]: Control Tracker Save (If Not Based On Expired Linearized Analysis Result)
        if not ar_expired:
            tcTracker_copied = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = tcTracker)
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                    prdAddress = ('ACCOUNTS', lID, 'positions', symbol, 'tradeControlTracker'), 
                                    prdContent = tcTracker_copied)
            self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                functionID     = 'onAccountUpdate', 
                                functionParams = {'updateType':     'UPDATED_POSITION', 
                                                  'updatedContent': (lID, symbol, 'tradeControlTracker')}, 
                                farrHandler    = None)
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': [((lID, 'positions', symbol, 'tradeControlTracker'), tcTracker_copied),]})
            
        #[6]: Trade Continuation Check
        if ar_expired:                  return
        if not self.__tradeStatus:
            if diagnosticTiming:
                paper_timing.skip(lID, symbol, la_openTime, 'account_stopped',
                                  currentPrice=position['currentPrice'], closePrice=la_cp)
            return
        if not position['tradeStatus']:
            if diagnosticTiming:
                paper_timing.skip(lID, symbol, la_openTime, 'position_stopped',
                                  currentPrice=position['currentPrice'], closePrice=la_cp)
            return

        #[7]: Update Trade Handlers
        position_ths = position['_tradeHandlers']
        th_genCnt    = position['_tradeHandlers_genCounter']
        th_new       = False
        for handler in tradeHandlers:
            th = {'type':              handler.action,
                  'side':              handler.side,
                  'tefVal':            handler.sizeValue,
                  'sizeType':          handler.sizeType,
                  'sizeValue':         handler.sizeValue,
                  'orderType':         handler.orderType,
                  'price':             handler.price,
                  'reduceOnly':        handler.reduceOnly,
                  'expiration':        handler.expiration,
                  'strategyID':        handler.strategyID,
                  'tradeConfigurationCode': position['tradeConfigurationCode'],
                  'timestamp':         la_openTime,
                  'id':                th_genCnt,
                  'generationTime_ns': time.time_ns(),
                  'suspendedTime_ns':  0}
            position_ths.append(th)
            if diagnosticTiming:
                th['_diagnosticTrace'] = diagnosticTrace
                th['_diagnosticDecision_ns'] = time.perf_counter_ns()
            self.__logger(message = (f"[{self.__localID}-{symbol}] A Trade Handler Generated.\n"
                                     f" * type:              {th['type']}\n"
                                     f" * side:              {th['side']}\n"
                                     f" * tefVal:            {th['tefVal']}\n"
                                     f" * timestamp:         {th['timestamp']}\n"
                                     f" * id:                {th['id']}\n"
                                     f" * generationTime_ns: {th['generationTime_ns']}\n"
                                     f" * suspendedTime_ns:  {th['suspendedTime_ns']}"
                                     ),
                          logType = 'Update',
                          color   = 'light_cyan')
            th_new = True
        if th_new:
            position['_tradeHandlers_genCounter'] += 1
    
    def __processTradeHandlers(self):
        if self.__accountType == ACCOUNT_TYPE_ACTUAL and (not self.__tradeStatus or self.__accountControlRequest is not None):
            for position in self.__positions.values():
                position['_tradeHandlers'].clear()
            return
        #[1]: Instances
        lID        = self.__localID
        tcs_loaded = self.__tradeConfigurations_loaded
        currencies = self.__currencies
        assets     = self.__assets
        func_gfOCRs   = order_formatting.getFormattedOCRString
        func_allocBal = self.__allocateBalance

        #[2]: Trade Handlers Processing
        for symbol, position in self.__positions.items():
            #[2-1]: Instances
            asset         = assets[position['quoteAsset']]
            precisions    = position['precisions']
            tradeHandlers = position['_tradeHandlers']

            #[2-2]: Status Check
            if not tradeHandlers:
                continue
            if position.get('_uncertainOrder') is not None:
                if self.__diagnostics.enabled():
                    self.__diagnostics.observe('decision_skipped', symbol=symbol, reason='order_state_uncertain')
                continue
            # Generic instructions age while an OCR is pending; cancellation
            # suspension compensation belongs only to the legacy TEF queue.
            now_ns = time.time_ns()
            now_s = time.time()
            retained = []
            for queued in tradeHandlers:
                if (queued['id'] is not None and queued['type'] != 'CANCEL' and
                    (queued.get('strategyID') not in (None, 'tef') or 'tradeConfigurationCode' in queued) and
                    queued.get('tradeConfigurationCode') != position.get('tradeConfigurationCode')):
                    continue
                if (queued.get('strategyID') not in (None, 'tef') and
                    ((queued.get('expiration') is not None and queued['expiration'] <= now_s) or
                     _TRADE_TRADEHANDLER_LIFETIME_NS < now_ns-queued['generationTime_ns'])):
                    self.__logger(message = f"An Expired Strategy Handler Was Discarded For {lID}-{symbol}.",
                                  logType = 'Warning', color = 'light_magenta')
                    continue
                retained.append(queued)
            tradeHandlers.clear()
            tradeHandlers.extend(retained)
            if not tradeHandlers: 
                continue
            #---[2-2-1]: Trade Handlers Preceding The Latest FSL Removal
            idx_fsl = None
            for idx, th_q in enumerate(tradeHandlers):
                if th_q['id'] is None: 
                    idx_fsl = idx
            if idx_fsl is not None:
                for _ in range(idx_fsl): 
                    tradeHandlers.popleft()
            # Explicit cancellations never target manual or protective requests.
            cancellations = [handler for handler in tradeHandlers if handler['type'] == 'CANCEL']
            for cancel in cancellations:
                tradeHandlers.remove(cancel)
                if ((cancel.get('expiration') is not None and cancel['expiration'] <= time.time()) or
                    _TRADE_TRADEHANDLER_LIFETIME_NS < time.time_ns()-cancel['generationTime_ns']-cancel['suspendedTime_ns']):
                    continue
                ocr = position['_orderCreationRequest']
                if (ocr is not None and ocr['status'] == 'RESTING' and
                    ocr.get('tradeHandlerID') is not None and ocr['logicSource'] in ('ENTRY', 'EXIT', 'CLEAR') and
                    cancel.get('strategyID') is not None and cancel['strategyID'] == ocr.get('strategyID') and
                    cancel.get('tradeConfigurationCode') is not None and
                    cancel['tradeConfigurationCode'] == ocr.get('tradeConfigurationCode') and
                    ocr['orderParams']['symbol'] == symbol and cancel['side'] == ocr['orderParams']['side']):
                    self.__orderCreationRequest_cancel(symbol = symbol)
                    self.__logger(message = f"OCR Canceling For {lID}-{symbol} By Explicit Strategy Handler.",
                                  logType = 'Update', color = 'light_green')
            if not tradeHandlers:
                continue
            #---[2-2-2]: OCR Check
            ocr = position['_orderCreationRequest']
            if ocr is not None:
                ocr_status  = ocr['status']
                ocr_thID    = ocr['tradeHandlerID']
                th_hasFSL   = (tradeHandlers[0]['id'] is None)
                th_newestID = tradeHandlers[-1]['id']
                tefReplacement = (ocr.get('strategyID') in (None, 'tef') and
                                  tradeHandlers[-1].get('strategyID') in (None, 'tef'))
                if (ocr_status == 'RESTING' and                                           #Is this OCR at a RESTING status?
                    ocr_thID is not None    and                                           #Was this OCR generated by a TEF trade handler?
                    (th_hasFSL or (tefReplacement and th_newestID is not None and ocr_thID < th_newestID))): #Is there an FSL trade handler or a newer tick handler?
                    self.__orderCreationRequest_cancel(symbol = symbol)
                    self.__logger(message = (f"OCR Canceling For {self.__localID}-{symbol} By Trade Handler.\n"
                                             f" * OCR: {func_gfOCRs(ocr = position['_orderCreationRequest'])}"),
                                  logType = 'Update',
                                  color   = 'light_green')
                continue
            #---[2-2-3]: Position Identity Control Requests Check
            if position['_marginTypeControlRequest'] is not None: continue
            if position['_leverageControlRequest']   is not None: continue

            #[2-3]: Position Preparation Check
            tc            = tcs_loaded.get(position['tradeConfigurationCode'])
            if tc is None:
                continue
            serverFilters = currencies[symbol]['info_server']['filters']
            
            #[2-4]: Trade Handler Selection & Expiration Check
            th = tradeHandlers.popleft()
            if self.__diagnostics.enabled():
                self.__diagnosticOrderContext = (symbol, th.get('id'), th.get('_diagnosticTrace'), th.get('_diagnosticDecision_ns'))
            th_type       = th['type']
            th_side       = th['side']
            th_tefVal     = th['tefVal']
            th_timestamp  = th['timestamp']
            th_id         = th['id']
            th_genTime_ns = th['generationTime_ns']
            if ((th.get('expiration') is not None and th['expiration'] <= time.time()) or
                _TRADE_TRADEHANDLER_LIFETIME_NS < time.time_ns()-th_genTime_ns-th['suspendedTime_ns']):
                self.__logger(message = (f"A Trade Handler Is Expired And Will Be Discarded.\n"
                                         f" * Local ID:             {lID}\n"
                                         f" * Symbol:               {symbol}\n"
                                         f" * Type:                 {th_type}\n"
                                         f" * Side:                 {th_side}\n"
                                         f" * TEF Value:            {th_tefVal}\n"
                                         f" * Generation Time [ns]: {th_genTime_ns}\n"), 
                              logType = 'Warning',
                              color   = 'light_magenta')
                continue

            #[2-4-1]: Order Type & Price Determination
            tc_orderType = th.get('orderType') or tc['orderType']
            if tc_orderType == 'ADAPTIVE': #'ADAPTIVE': LIMIT By Default, MARKET On A TEF Direction Reversal (CLEAR)
                if th_type == 'CLEAR': tc_orderType = 'MARKET'
                else:                  tc_orderType = 'LIMIT'
            if tc_orderType == 'LIMIT':
                tickSize = None
                for serverFilter in serverFilters:
                    if serverFilter['filterType'] == 'PRICE_FILTER':
                        tickSize = float(serverFilter['tickSize'])
                        break
                if th.get('price') is not None: price_raw = th['price']
                elif th_side == 'BUY':          price_raw = position['currentPrice']*(1-tc['orderOffset'])
                elif th_side == 'SELL':         price_raw = position['currentPrice']*(1+tc['orderOffset'])
                if tickSize is None:
                    tc_orderPrice = round(price_raw, precisions['price'])
                else:
                    tickDecimals = max(0, -math.floor(math.log10(tickSize)))
                    if   th_side == 'BUY':  tc_orderPrice = round(math.floor(price_raw/tickSize)*tickSize, tickDecimals)
                    elif th_side == 'SELL': tc_orderPrice = round(math.ceil(price_raw/tickSize)*tickSize,  tickDecimals)
            else:
                tc_orderPrice = None

            #[2-5]: Handling
            #---[2-5-1]: ENTRY
            if th_type == 'ENTRY':
                if th.get('strategyID') == 'two_symbol_measurement':
                    guard = self.__measurementControl()
                    if (not self.__measurementConfigured() or not guard.armed or guard.halted or guard.uncertain or
                            guard.received is None or not 0 <= time.time()-guard.received <= 10 or
                            position.get('quantity') or
                            (guard.last_entry is not None and time.time()-guard.last_entry < 360*(2**min(guard.level, 20))) or
                            any(p.get('quantity') or p.get('_orderCreationRequest') is not None or p.get('_tradeHandlers')
                                for p in self.__positions.values() if p is not position and
                                p.get('tradeConfigurationCode') in (
                                    self.__positions['XRPUSDT'].get('tradeConfigurationCode'),
                                    self.__positions['RKLBUSDT'].get('tradeConfigurationCode')))):
                        continue
                #[2-5-1-1]: Post Stop Loss Reentry Check
                if not tc['postStopLossReentry'] and position['tradeControlTracker']['slExited'] is not None:
                    continue

                #[2-5-1-2]: Reduce Only Check
                if position['reduceOnly'] or th.get('reduceOnly', False):
                    continue
                if (th.get('strategyID') not in (None, 'tef') and
                    tc['direction'] not in ('BOTH', 'LONG' if th_side == 'BUY' else 'SHORT')):
                    continue

                #[2-5-1-3]: Balance Commitment Check
                balance_allocated = position['allocatedBalance'] or func_allocBal(symbol = symbol, apply = False)
                balance_committed = abs(position['quantity'])*position['entryPrice']/tc['leverage'] if position['entryPrice'] is not None else 0
                if th.get('sizeType', 'TARGET_EXPOSURE') == 'TARGET_EXPOSURE' and th.get('strategyID') in (None, 'tef'):
                    balance_toCommit  = balance_allocated*abs(th_tefVal)
                    balance_toEnter   = balance_toCommit-balance_committed
                    if not (0 < balance_toEnter):
                        continue

                    balance_toEnter_eff = min(balance_toEnter, asset['availableBalance'])
                    if not (0 < balance_toEnter_eff):
                        continue

                    #[2-5-1-4]: Quantity Determination
                    quantity_minUnit = pow(10, -precisions['quantity'])
                    quantity         = round(int((balance_toEnter_eff/position['currentPrice']*tc['leverage'])/quantity_minUnit)*quantity_minUnit, precisions['quantity'])
                else:
                    quantity = order_sizing.getExplicitOrderQuantity(dict(th, price = tc_orderPrice), position, balance_allocated,
                                                                      asset['availableBalance'], tc['leverage'], precisions['quantity'])
                if quantity < 0: 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded. - 'NEGATIVE QUANTITY'\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue
                if quantity == 0: 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded. - 'ZERO QUANTITY'\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Update',
                                  color   = 'light_yellow')
                    continue

                #[2-5-1-5]: Server Filter Test
                serverFilterTest = order_filters.checkServerFilters(serverFilters = serverFilters,
                                                                        orderType     = tc_orderType,
                                                                        quantity      = quantity,
                                                                        price         = tc_orderPrice,
                                                                        currentPrice  = position['currentPrice'],
                                                                        isEntry       = True)
                if serverFilterTest is not None:
                    self.__logger(message = (f"A Trade Handler Failed Server Filter Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}\n"
                                             f" * Server Filter Test:   {serverFilterTest}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-1-6]: Side Confirm
                if not ((position['quantity'] <= 0 and th_side == 'SELL') or \
                        (0 <= position['quantity'] and th_side == 'BUY')): 
                    self.__logger(message = (f"A Trade Handler Failed Side Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-1-7]: Finally
                func_allocBal(symbol = symbol, apply = True)
                ocrGenResult = self.__orderCreationRequest_generate(symbol          = symbol,
                                                                    logicSource     = 'ENTRY',
                                                                    orderType       = tc_orderType,
                                                                    side            = th_side,
                                                                    quantity        = quantity,
                                                                    price           = tc_orderPrice,
                                                                    tcTrackerUpdate = None,
                                                                    ipcRID          = None,
                                                                    tradeHandlerID  = th_id,
                                                                    strategyID      = th.get('strategyID'))
                if ocrGenResult:
                    self.__logger(message = (f"OCR Generated For {self.__localID}-{symbol} By Trade Handler.\n"
                                             f" * OCR: {func_gfOCRs(ocr = position['_orderCreationRequest'])}"),
                                  logType = 'Update',
                                  color   = 'light_green')
                
            #---[2-5-2]: CLEAR
            elif th_type == 'CLEAR':
                #[2-5-2-1]: Quantity Determination
                quantity = round(abs(position['quantity']), precisions['quantity'])
                if not 0 < quantity: 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-2-2]: Server Filter Test
                serverFilterTest = order_filters.checkServerFilters(serverFilters = serverFilters,
                                                                        orderType     = tc_orderType,
                                                                        quantity      = quantity,
                                                                        price         = tc_orderPrice,
                                                                        currentPrice  = position['currentPrice'],
                                                                        isEntry       = False)
                if serverFilterTest is not None:
                    self.__logger(message = (f"A Trade Handler Failed Server Filter Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}\n"
                                             f" * Server Filter Test:   {serverFilterTest}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-2-3]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')): 
                    self.__logger(message = (f"A Trade Handler Failed Side Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-2-4]: Finally
                ocrGenResult = self.__orderCreationRequest_generate(symbol          = symbol,
                                                                    logicSource     = 'CLEAR',
                                                                    orderType       = tc_orderType,
                                                                    side            = th_side,
                                                                    quantity        = quantity,
                                                                    price           = tc_orderPrice,
                                                                    tcTrackerUpdate = None,
                                                                    ipcRID          = None,
                                                                    tradeHandlerID  = th_id,
                                                                    strategyID      = th.get('strategyID'))
                if ocrGenResult:
                    self.__logger(message = (f"OCR Generated For {self.__localID}-{symbol} By Trade Handler.\n"
                                             f" * OCR: {func_gfOCRs(ocr = position['_orderCreationRequest'])}"),
                                  logType = 'Update',
                                  color   = 'light_green')
                
            #---[2-5-3]: EXIT
            elif th_type == 'EXIT':
                #[2-5-3-1]: Balance Commitment Check
                balance_allocated = position['allocatedBalance'] or func_allocBal(symbol = symbol, apply = False)
                balance_committed = abs(position['quantity'])*position['entryPrice']/tc['leverage'] if position['entryPrice'] is not None else 0
                if th.get('sizeType', 'TARGET_EXPOSURE') == 'TARGET_EXPOSURE' and th.get('strategyID') in (None, 'tef'):
                    balance_toCommit  = balance_allocated*abs(th_tefVal)
                    balance_toEnter   = balance_toCommit-balance_committed
                    if not(balance_toEnter < 0): continue

                    #[2-5-3-2]: Quantity Determination
                    if th_tefVal == 0.0:
                        quantity = abs(position['quantity'])
                    else:
                        quantity_minUnit = pow(10, -precisions['quantity'])
                        quantity         = round(int((-balance_toEnter/position['entryPrice']*tc['leverage'])/quantity_minUnit)*quantity_minUnit, precisions['quantity'])
                else:
                    quantity = order_sizing.getExplicitOrderQuantity(dict(th, price = tc_orderPrice), position, balance_allocated,
                                                                      asset['availableBalance'], tc['leverage'], precisions['quantity'])
                if quantity < 0: 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded. - 'NEGATIVE QUANTITY'\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue
                if quantity == 0: 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded. - 'ZERO QUANTITY'\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Update',
                                  color   = 'light_yellow')
                    continue

                #[2-5-3-3]: Server Filter Test
                serverFilterTest = order_filters.checkServerFilters(serverFilters = serverFilters,
                                                                        orderType     = tc_orderType,
                                                                        quantity      = quantity,
                                                                        price         = tc_orderPrice,
                                                                        currentPrice  = position['currentPrice'],
                                                                        isEntry       = False)
                if serverFilterTest is not None:
                    self.__logger(message = (f"A Trade Handler Failed Server Filter Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}\n"
                                             f" * Server Filter Test:   {serverFilterTest}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-3-4]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')): 
                    self.__logger(message = (f"A Trade Handler Failed Side Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-3-5]: Finally
                ocrGenResult = self.__orderCreationRequest_generate(symbol          = symbol,
                                                                    logicSource     = 'EXIT',
                                                                    orderType       = tc_orderType,
                                                                    side            = th_side,
                                                                    quantity        = quantity,
                                                                    price           = tc_orderPrice,
                                                                    tcTrackerUpdate = None,
                                                                    ipcRID          = None,
                                                                    tradeHandlerID  = th_id,
                                                                    strategyID      = th.get('strategyID'))
                if ocrGenResult:
                    self.__logger(message = (f"OCR Generated For {self.__localID}-{symbol} By Trade Handler.\n"
                                             f" * OCR: {func_gfOCRs(ocr = position['_orderCreationRequest'])}"),
                                  logType = 'Update',
                                  color   = 'light_green')

            #---[2-5-4]: FSLIMMED & FSLCLOSE
            elif th_type == 'FSLIMMED' or th_type == 'FSLCLOSE':
                #[2-5-4-1]: Quantity Determination
                quantity = round(abs(position['quantity']), precisions['quantity'])
                if not (0 < quantity): 
                    self.__logger(message = (f"A Trade Handler Failed Quantity Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-4-2]: Server Filter Test
                serverFilterTest = order_filters.checkServerFilters(serverFilters = serverFilters,
                                                                        orderType     = 'MARKET',
                                                                        quantity      = quantity,
                                                                        price         = None,
                                                                        currentPrice  = position['currentPrice'],
                                                                        isEntry       = False)
                if serverFilterTest is not None:
                    self.__logger(message = (f"A Trade Handler Failed Server Filter Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}\n"
                                             f" * Quantity - Trade:     {quantity}\n"
                                             f" * Server Filter Test:   {serverFilterTest}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-4-3]: Side Confirm
                if not ((position['quantity'] < 0 and th_side == 'BUY') or \
                        (0 < position['quantity'] and th_side == 'SELL')): 
                    self.__logger(message = (f"A Trade Handler Failed Side Test And Will Be Discarded.\n"
                                             f" * Local ID:             {lID}\n"
                                             f" * Symbol:               {symbol}\n"
                                             f" * Type:                 {th_type}\n"
                                             f" * Side:                 {th_side}\n"
                                             f" * TEF Value:            {th_tefVal}\n"
                                             f" * Generation Time [ns]: {th_genTime_ns}\n"
                                             f" * Quantity - Current:   {position['quantity']}"), 
                                  logType = 'Warning',
                                  color   = 'light_magenta')
                    continue

                #[2-5-4-4]: Finally
                if   position['quantity'] < 0: slTriggeredSide = 'SHORT'
                elif 0 < position['quantity']: slTriggeredSide = 'LONG'
                ocrGenResult = self.__orderCreationRequest_generate(symbol          = symbol,
                                                                    logicSource     = th_type,
                                                                    orderType       = 'MARKET',
                                                                    side            = th_side,
                                                                    quantity        = quantity,
                                                                    price           = None,
                                                                    tcTrackerUpdate = {'slExited': {'onComplete': (slTriggeredSide, th_timestamp), 
                                                                                                    'onPartial':  (slTriggeredSide, th_timestamp), 
                                                                                                    'onFail':     (slTriggeredSide, th_timestamp)}},
                                                                    ipcRID          = None,
                                                                    tradeHandlerID  = th_id,
                                                                    strategyID      = th.get('strategyID'))
                if ocrGenResult:
                    self.__logger(message = (f"OCR Generated For {self.__localID}-{symbol} By Trade Handler.\n"
                                             f" * OCR: {func_gfOCRs(ocr = position['_orderCreationRequest'])}"),
                                  logType = 'Update',
                                  color   = 'light_green')
    
    def __orderCreationRequest_generate(self, symbol, logicSource, orderType, side, quantity, price, tcTrackerUpdate = None, ipcRID = None, tradeHandlerID = None, strategyID = None):
        if self.__positions[symbol].get('_uncertainOrder') is not None:
            if self.__diagnostics.enabled():
                self.__diagnostics.observe('order_request_blocked', symbol=symbol, reason='order_state_uncertain')
            return False
        #[1]: Instances
        lID        = self.__localID
        aType      = self.__accountType
        position   = self.__positions[symbol]
        precisions = position['precisions']
        clearSafety = position.get('tradeControlTracker', {}).get('clearSafety')
        if clearSafety is not None and (logicSource == 'ENTRY' or
                logicSource == 'CLEAR' and tradeHandlerID is not None and ipcRID is None):
            if self.__diagnostics.enabled():
                self.__diagnostics.observe('order_request_blocked', trace=clearSafety['trace'], symbol=symbol,
                                           reason='clear_incomplete')
            return False

        #[2]: OCR Check
        if (aType == ACCOUNT_TYPE_ACTUAL and ipcRID is None
                and (not self.__tradeStatus or self.__accountControlRequest is not None)):
            return False
        if position['_orderCreationRequest'] is not None: 
            self.__logger(message = (f"OCR Generation Failed - OCR Not Empty.\n"
                                     f" * Local ID:          {lID}\n"
                                     f" * Symbol:            {symbol}\n"
                                     f" * Logic Source:      {logicSource}\n"
                                     f" * Order Type:        {orderType}\n"
                                     f" * Side:              {side}\n"
                                     f" * Quantity:          {quantity}\n"
                                     f" * Price:             {price}\n"
                                     f" * TC Tracker Update: {tcTrackerUpdate}\n"
                                     f" * IPC RID:           {ipcRID}"
                                     ), 
                          logType = 'Warning',
                          color   = 'light_red')
            return False
        
        #[3]: OCR Generation
        if   side == 'BUY':  targetQuantity = round(position['quantity']+quantity, precisions['quantity'])
        elif side == 'SELL': targetQuantity = round(position['quantity']-quantity, precisions['quantity'])
        clientOrderID = Account.__nextClientOrderID()
        orderParams   = {'symbol':           symbol,
                         'side':             side,
                         'type':             orderType,
                         'quantity':         quantity,
                         'reduceOnly':       (logicSource != 'ENTRY'),
                         'newClientOrderId': clientOrderID}
        if orderType == 'LIMIT':
            orderParams['price']       = price
            orderParams['timeInForce'] = 'GTX'
        ocr = {'logicSource':          logicSource,
               'forceClearRID':        ipcRID,
               'clientOrderID':        clientOrderID,
               'status':               'DISPATCHED',
               'originalQuantity':     position['quantity'],
               'targetQuantity':       targetQuantity,
               'executedQuantity':     0.0,
               'orderParams':          orderParams,
               'tcTrackerUpdate':      tcTrackerUpdate,
               'dispatchID':           None,
               'lastRequestReceived':  False,
               'results':              [],
               'nAttempts':            1,
               'cancelTime_ns':        None,
               'tradeHandlerID':       tradeHandlerID}
        ocr['strategyID'] = strategyID
        ocr['tradeConfigurationCode'] = position['tradeConfigurationCode']
        position['_orderCreationRequest'] = ocr
        if self.__diagnostics.enabled():
            ocr['_requestSentByStage_ns'] = {'create': time.perf_counter_ns()}
            self.__orderDiagnosticTrace(ocr, symbol)
            if self.__measurementPaperEnabled() and strategyID == 'two_symbol_measurement' and logicSource == 'CLEAR':
                guard = self.__measurementControl()
                episodes = getattr(self, '_Account__measurementClearDiagnostics', None)
                if episodes is None:
                    episodes = self.__measurementClearDiagnostics = {}
                episode = episodes.get(symbol)
                if episode is None or not guard.clear_attempts.get(symbol):
                    episode = episodes[symbol] = dict(trace=ocr['_diagnosticTrace'], failures=set())
                ocr['_diagnosticTrace'] = episode['trace']
                ocr['_diagnosticRequestFailures'] = episode['failures']
            context = getattr(self, '_Account__diagnosticOrderContext', None)
            if context is not None and tradeHandlerID is not None and context[:2] == (symbol, tradeHandlerID):
                decision = context[3]
                if decision is not None:
                    self.__diagnostics.observe('decision_to_order_ms', (time.perf_counter_ns()-decision)/1e6,
                                               trace=ocr.get('_diagnosticTrace'), symbol=symbol)
            self.__diagnostics.observe('order_request', trace=ocr.get('_diagnosticTrace'), symbol=symbol, stage='create', code=logicSource)
        if self.__automatedClear(ocr):
            self.__trackClearSafety(symbol, ocr, pending=True)
        if self.__measurementPaperEnabled() and strategyID == 'two_symbol_measurement':
            self.__measurementControl().request(time.time(), symbol, logicSource)
        if strategyID == 'two_symbol_measurement' and logicSource == 'ENTRY':
            self.__measurementControl().entry(time.time(), symbol)

        #[4]: Request Dispatch
        #---[4-1]: Virtual
        if aType == ACCOUNT_TYPE_VIRTUAL:
            ocr['dispatchID'] = self.__virtualServer.createOrder(localID     = lID,
                                                                 symbol      = symbol,
                                                                 orderParams = ocr['orderParams'].copy())
        #---[4-2]: Actual
        elif aType == ACCOUNT_TYPE_ACTUAL:
            ocr['dispatchID'] = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI', 
                                                    functionID     = 'createOrder', 
                                                    functionParams = {'localID':        lID, 
                                                                      'positionSymbol': symbol, 
                                                                      'orderParams':    ocr['orderParams'].copy(),
                                                                      **({'measurementStrategyID': strategyID} if strategyID == 'two_symbol_measurement' or self.__diagnostics.enabled() else {})},
                                                    farrHandler    = self.__farr_onPositionControlResponse)
            
        #[5]: Finally
        return True
    
    def __orderCreationRequest_regenerate(self, symbol, quantity_unfilled):
        #[1]: Instances
        lID      = self.__localID
        aType    = self.__accountType
        position = self.__positions[symbol]
        ocr      = position['_orderCreationRequest']
        
        #[2]: OCR Update
        clientOrderID = Account.__nextClientOrderID()
        ocr['clientOrderID']                   = clientOrderID
        ocr['status']                          = 'DISPATCHED'
        ocr['executedQuantity']                = 0.0
        ocr['orderParams']['newClientOrderId'] = clientOrderID
        ocr['orderParams']['quantity']         = quantity_unfilled
        ocr['lastRequestReceived']             = False
        ocr['nAttempts']                      += 1
        if self.__diagnostics.enabled():
            ocr['_requestSentByStage_ns'] = {'create': time.perf_counter_ns()}
            self.__diagnostics.observe('order_retry', ocr['nAttempts'], trace=self.__orderDiagnosticTrace(ocr, symbol),
                                       symbol=symbol, stage='create', code=ocr['logicSource'],
                                       reason=ocr.get('_retryReason', 'confirmed_rejection'))
        if self.__automatedClear(ocr):
            self.__trackClearSafety(symbol, ocr, pending=True)

        #[3]: Request Dispatch
        ocr['createDispatchID'] = None
        ocr['fillResult'] = None
        ocr['orderStatusPending'] = False
        for key in ('_cancelAttempts', '_cancelRetryAfter', '_cancelRetryQuantity', '_cancelRetryBlocked',
                    '_measurementCancelAttempts', '_measurementCancelRetryAfter', '_clearAwaitingSnapshot'):
            ocr.pop(key, None)
        #---[3-1]: Virtual
        if aType == ACCOUNT_TYPE_VIRTUAL:
            ocr['dispatchID'] = self.__virtualServer.createOrder(localID     = lID,
                                                                 symbol      = symbol,
                                                                 orderParams = ocr['orderParams'].copy())
        #---[3-2]: Actual
        elif aType == ACCOUNT_TYPE_ACTUAL:
            ocr['dispatchID'] = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI', 
                                                    functionID     = 'createOrder', 
                                                    functionParams = {'localID':        lID, 
                                                                      'positionSymbol': symbol, 
                                                                      'orderParams':    ocr['orderParams'].copy(),
                                                                      **({'measurementStrategyID': ocr.get('strategyID')} if self.__diagnostics.enabled() or ocr.get('strategyID') == 'two_symbol_measurement' else {})},
                                                    farrHandler    = self.__farr_onPositionControlResponse)
    
    def __orderCreationRequest_terminate(self, symbol, quantity_new):
        #[1]: Instances
        lID      = self.__localID
        position = self.__positions[symbol]
        ocr      = position['_orderCreationRequest']

        #[2]: Update Mode Determination
        ocr_tQuantity = ocr['targetQuantity']
        ocr_oQuantity = ocr['originalQuantity']
        if quantity_new == ocr_tQuantity: 
            updateMode = 'onComplete'
        else:
            if ocr_tQuantity < ocr_oQuantity:
                if ocr_tQuantity < quantity_new and quantity_new < ocr_oQuantity: updateMode = 'onPartial'
                else:                                                             updateMode = 'onFail'
            elif ocr_oQuantity < ocr_tQuantity:
                if ocr_oQuantity < quantity_new and quantity_new < ocr_tQuantity: updateMode = 'onPartial'
                else:                                                             updateMode = 'onFail'
            else: updateMode = 'onFail'

        #[3]: Trade Control Tracker Update
        if ocr['tcTrackerUpdate'] is not None:
            trade_control_tracker.updateTradeControlTracker(position                  = position,
                                                        tradeControlTrackerUpdate = ocr['tcTrackerUpdate'], 
                                                        updateMode                = updateMode)
            tcTracker_copied = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                    prdAddress    = ('ACCOUNTS', lID, 'positions', symbol, 'tradeControlTracker'), 
                                    prdContent    = tcTracker_copied)
            self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                functionID     = 'onAccountUpdate', 
                                functionParams = {'updateType': 'UPDATED_POSITION', 
                                                  'updatedContent': (lID, symbol, 'tradeControlTracker')}, 
                                farrHandler    = None)
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': [((lID, 'positions', symbol, 'tradeControlTracker'), tcTracker_copied),]})

        #[4]: Abrupt Clearing Record
        lSource = ocr['logicSource']
        if lSource in ('FSLIMMED', 'FSLCLOSE'):
            self.__trade_onAbruptClearing(symbol       = symbol, 
                                          clearingType = lSource)
            
        #[5]: Force Clear Response    
        if ocr['forceClearRID'] is not None:
            fcComplete = (updateMode == 'onComplete')
            if fcComplete: msg = f"Account '{lID}' Position '{symbol}' Position Force Clear Successful!"
            else:          msg = f"Account '{lID}' Position '{symbol}' Position Force Clear Failed"
            self.__ipcA.sendFARR(targetProcess  = 'GUI', 
                                 functionResult = {'localID':        lID, 
                                                   'positionSymbol': symbol, 
                                                   'responseOn':     'FORCECLEARPOSITION',
                                                   'result':         fcComplete,
                                                   'message':        msg}, 
                                 requestID      = ocr['forceClearRID'], 
                                 complete       = True)
            
        #[6]: Trade Handlers Suspension Compensation
        if ocr['cancelTime_ns'] is not None:
            suspended_ns = time.time_ns()-ocr['cancelTime_ns']
            for th in position['_tradeHandlers']:
                if th.get('strategyID') in (None, 'tef'):
                    th['suspendedTime_ns'] += suspended_ns

        #[7]: OCR Initialization
        position['_orderCreationRequest'] = None

    def __orderCreationRequest_cancel(self, symbol):
        #[1]: Instances
        lID      = self.__localID
        aType    = self.__accountType
        position = self.__positions[symbol]
        ocr      = position['_orderCreationRequest']

        # Repeated cancellation must keep the same live request and cannot race
        # an outstanding cancellation or an unresolved exchange result.
        if ocr is None or ocr.get('status') == 'CANCELING':
            return False
        retryAfter = ocr.get('_cancelRetryAfter')
        if ocr.get('_cancelRetryBlocked'):
            return False
        if retryAfter is not None:
            snapshot = getattr(self, '_Account__orderSnapshot', None)
            confirmed = (snapshot is not None and
                         self.__freshSnapshot(time.time(), snapshot['started'], snapshot['completed'], retryAfter)
                         and snapshot['quantities'].get(symbol) == ocr.get('_cancelRetryQuantity'))
            if not confirmed and self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
                # Legacy virtual observations are synchronous in-process
                # snapshots, so their receipt is also their request start.
                guard = self.__measurementControl()
                confirmed = (self.__freshSnapshot(time.time(), guard.received, guard.received, retryAfter)
                             and guard.quantities.get(symbol) == ocr.get('_cancelRetryQuantity'))
            if not confirmed or position['quantity'] != ocr.get('_cancelRetryQuantity'):
                if self.__diagnostics.enabled():
                    self.__diagnostics.observe('order_retry_blocked', symbol=symbol, stage='cancel', reason='snapshot_unconfirmed')
                return False
        if ocr.get('_cancelAttempts', 0) >= _TRADE_MAXIMUMOCRGENERATIONATTEMPTS:
            ocr['_cancelRetryBlocked'] = True
            if self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
                self.__measurementControl().lock('virtual_cancel_attempt_limit')
            if self.__diagnostics.enabled():
                self.__diagnostics.incident('order_retry_limit', trace=self.__orderDiagnosticTrace(ocr, symbol),
                                            symbol=symbol, stage='cancel')
            return False

        if ocr is not None and self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
            guard = self.__measurementControl()
            if guard.uncertain:
                return False
            if (ocr.get('_measurementCancelRetryAfter') is not None and
                    (guard.received is None or guard.received <= ocr['_measurementCancelRetryAfter'])):
                return False
            if ocr.get('_measurementCancelAttempts', 0) >= _TRADE_MAXIMUMOCRGENERATIONATTEMPTS:
                guard.lock('virtual_cancel_attempt_limit')
                return False
            ocr['_measurementCancelAttempts'] = ocr.get('_measurementCancelAttempts', 0)+1

        #[2]: OCR Check
        if ocr is None:
            return False

        #[3]: Cancellation Request Dispatch
        ocr['_cancelAttempts'] = ocr.get('_cancelAttempts', 0)+1
        if self.__diagnostics.enabled():
            ocr.setdefault('_requestSentByStage_ns', {})['cancel'] = time.perf_counter_ns()
            self.__diagnostics.observe('order_request' if retryAfter is None else 'order_retry',
                                ocr['_cancelAttempts'], trace=self.__orderDiagnosticTrace(ocr, symbol), symbol=symbol, stage='cancel')
        if ocr.get('createDispatchID') is None:
            ocr['createDispatchID'] = ocr['dispatchID']
            lastResult = ocr['results'][-1] if ocr['results'] else None
            previousFill = None
            if lastResult is not None:
                previousResponse = dict(lastResult, localID = lID, positionSymbol = symbol)
                previousFill = self.__getMatchingOrderResult(functionResult = previousResponse, ocr = ocr)
            ocr['fillResult'] = previousFill.copy() if previousFill is not None else None
        #---[3-1]: Virtual
        if aType == ACCOUNT_TYPE_VIRTUAL:
            ocr['dispatchID'] = self.__virtualServer.cancelOrder(localID       = lID,
                                                                 symbol        = symbol,
                                                                 clientOrderID = ocr['clientOrderID'])
        #---[3-2]: Actual
        elif aType == ACCOUNT_TYPE_ACTUAL:
            ocr['dispatchID'] = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI', 
                                                    functionID     = 'cancelOrder', 
                                                    functionParams = {'localID':        lID, 
                                                                      'positionSymbol': symbol, 
                                                                      'clientOrderID':  ocr['clientOrderID']}, 
                                                    farrHandler    = self.__farr_onPositionControlResponse)

        #[4]: Status Update
        ocr['status']        = 'CANCELING'
        ocr['cancelTime_ns'] = time.time_ns()
        
        #[5]: Finally
        return True
    
    def __trade_checkTrade(self, symbol, quantity_new, entryPrice_new):
        #[1]: Instances
        lID        = self.__localID
        position   = self.__positions[symbol]
        qAsset     = position['quoteAsset']
        precisions = position['precisions']
        ocr        = position['_orderCreationRequest']
        asset      = self.__assets[qAsset]
        func_log    = self.__logger
        func_gfOCRs = order_formatting.getFormattedOCRString

        #[2]: Trade Quantity Tracking
        if ocr is None:
            quantity_delta_filled  = 0
            quantity_unfilled      = 0
            quantity_delta_unknown = round(quantity_new-position['quantity'], precisions['quantity'])
        else:
            ocr_result      = ocr['results'][-1]
            ocr_orderResult = ocr_result['orderResult']
            ocr_orderParams = ocr['orderParams']
            quantity_delta  = round(quantity_new-position['quantity'], precisions['quantity'])
            if ocr_result['result']:
                eq_reported       = ocr_orderResult['executedQuantity']
                eq_delta          = round(eq_reported-ocr['executedQuantity'],                 precisions['quantity'])
                quantity_unfilled = round(ocr_orderResult['originalQuantity']-eq_reported,     precisions['quantity'])
                if   ocr_orderResult['side'] == 'BUY':  quantity_delta_filled =  eq_delta
                elif ocr_orderResult['side'] == 'SELL': quantity_delta_filled = -eq_delta
                quantity_delta_unknown = round(quantity_delta-quantity_delta_filled, precisions['quantity'])
            else:
                eq_reported            = ocr['executedQuantity']
                eq_delta               = 0
                quantity_delta_filled  = 0
                quantity_unfilled      = round(ocr_orderParams['quantity']-eq_reported, precisions['quantity'])
                quantity_delta_unknown = quantity_delta

            #[2-1]: Pending Attribution Check
            #---(Account data may reflect a fill before its order response arrives. If the unexplained change fits
            #---within the live order's outstanding quantity, attribute it to that order and await its response.)
            if quantity_delta_unknown != 0 and ocr['status'] in ('DISPATCHED', 'RESTING', 'CANCELING'):
                if   ocr_orderParams['side'] == 'BUY':  isAttributable = (0 < quantity_delta_unknown  and quantity_delta_unknown <= quantity_unfilled)
                elif ocr_orderParams['side'] == 'SELL': isAttributable = (quantity_delta_unknown < 0  and -quantity_unfilled <= quantity_delta_unknown)
                else:                                   isAttributable = False
                if isAttributable:
                    func_log(message = (f"A Quantity Change Within The Live Order's Outstanding Quantity Detected For {lID}-{symbol}. Awaiting Its Response.\n"
                                        f" * Order Side:         {ocr_orderParams['side']}\n"
                                        f" * Q_Delta - Unknown:  {auxiliaries.floatToString(number = quantity_delta_unknown, precision = precisions['quantity'])}\n"
                                        f" * Q_Delta - Unfilled: {auxiliaries.floatToString(number = quantity_unfilled,      precision = precisions['quantity'])}"), 
                             logType = 'Update', 
                             color   = 'light_blue')
                    quantity_delta_unknown = 0

        #[3]: Quantity Deltas Handling
        #---[3-1]: Known Trade
        if ocr is not None:
            #[3-1-1]: OCR Result
            ocr_result      = ocr['results'][-1]
            ocr_orderResult = ocr_result['orderResult']
            ocr_orderParams = ocr['orderParams']
            ocrHandler      = None
            ocr['lastRequestReceived'] = False

            #[3-1-2]: Last Result Successful
            if ocr_result['result']:
                #[3-1-2-1]: Trade Result Interpretation
                if quantity_delta_filled != 0 and ocr_orderResult['averagePrice'] is not None:
                    if self.__diagnostics.enabled():
                        self.__diagnostics.observe('order_account_fill', trace=self.__orderDiagnosticTrace(ocr, symbol),
                                                   symbol=symbol, stage=ocr_orderResult['status'], code=ocr['logicSource'])
                    #[3-1-2-1-1]: Quantity
                    quantity_new_ocr      = round(position['quantity']+quantity_delta_filled,  precisions['quantity'])
                    quantity_dirDelta_ocr = round(abs(quantity_new_ocr)-abs(position['quantity']), precisions['quantity'])

                    #[3-1-2-1-2]: Cost, Profit & Entry Price (New values computed here are not in account of an unknown trade quantity, hence being the reason why quantity_new and entryPrice_new is computed, rather than being imported)
                    if 0 < quantity_dirDelta_ocr: #Position Size Increased
                        #Entry Price
                        if position['quantity'] == 0: notional_prev = 0
                        else:                         notional_prev = abs(position['quantity'])*position['entryPrice']
                        notional_new       = notional_prev+quantity_dirDelta_ocr*ocr_orderResult['averagePrice']
                        entryPrice_new_ocr = round(notional_new/abs(quantity_new_ocr), precisions['price'])
                        #Profit
                        profit = 0

                    else: #Position Size Decreased
                        #Entry Price
                        if quantity_new_ocr == 0: entryPrice_new_ocr = None
                        else:                     entryPrice_new_ocr = position['entryPrice']
                        #Profit
                        if   ocr_orderParams['side'] == 'BUY':  profit = round(eq_delta*(position['entryPrice']-ocr_orderResult['averagePrice']), precisions['quote'])
                        elif ocr_orderParams['side'] == 'SELL': profit = round(eq_delta*(ocr_orderResult['averagePrice']-position['entryPrice']), precisions['quote'])
                    tradingFee        = round(eq_delta*ocr_orderResult['averagePrice']*_TRADINGFEE[position['contractType']][ocr_orderParams['type']][qAsset], precisions['quote'])
                    walletBalance_new = round(asset['walletBalance']+profit-tradingFee,                                                                        precisions['quote'])

                    if self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement':
                        self.__measurementControl().fill(symbol, ocr['logicSource'], eq_delta,
                                                         tradingFee, quantity_new_ocr, profit)

                    #[3-1-2-1-3]: Queue Trade Log Save in Account Storage
                    tradeLog = {'timestamp':          time.time(),
                                'positionSymbol':     symbol,
                                'logicSource':        ocr['logicSource'],
                                'requestComplete':    (ocr_orderResult['originalQuantity'] == ocr_orderResult['executedQuantity']),
                                'side':               ocr_orderParams['side'],
                                'quantity':           eq_delta,
                                'price':              ocr_orderResult['averagePrice'],
                                'profit':             profit,
                                'tradingFee':         tradingFee,
                                'totalQuantity':      quantity_new_ocr,
                                'entryPrice':         entryPrice_new_ocr,
                                'walletBalance':      walletBalance_new,
                                'tradeControlTracker': trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])}
                    self.__accountStorage.queueWrite(functionID     = 'addAccountTradeLog',
                                                     functionParams = {'localID':  lID,
                                                                       'tradeLog': tradeLog})
                    self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                        functionID     = 'onAccountUpdate', 
                                        functionParams = {'updateType': 'NEW_TRADELOG', 'updatedContent': (lID, tradeLog)}, 
                                        farrHandler    = None)
                    
                    #[3-1-2-1-4]: Update Periodic Report
                    self.__updatePeriodicReport_onTrade(symbol      = symbol, 
                                                        side        = ocr_orderParams['side'], 
                                                        logicSource = ocr['logicSource'], 
                                                        profit      = profit)
                    
                    #[3-1-2-1-5]: Console Print
                    func_log(message = (f"Successful OCR Result Received For {lID}-{symbol}.\n"
                                        f" * LogicSource:       {tradeLog['logicSource']}\n"
                                        f" * Request Complete:  {str(tradeLog['requestComplete'])}\n"
                                        f" * Side:              {tradeLog['side']}\n"
                                        f" * Traded   Quantity: {auxiliaries.floatToString(number = eq_delta,                            precision = precisions['quantity'])}\n"
                                        f" * Unfilled Quantity: {auxiliaries.floatToString(number = quantity_unfilled,                   precision = precisions['quantity'])}\n"
                                        f" * Price:             {auxiliaries.floatToString(number = ocr_orderResult['averagePrice'],     precision = precisions['price'])} {position['quoteAsset']}\n"
                                        f" * Profit:            {auxiliaries.floatToString(number = profit,                              precision = precisions['quote'])} {position['quoteAsset']}\n"
                                        f" * TradingFee:        {auxiliaries.floatToString(number = tradingFee,                          precision = precisions['quote'])} {position['quoteAsset']}"), 
                             logType = 'Update', 
                             color   = 'light_cyan')

                    #[3-1-2-1-6]: Position & Tracker Update
                    position['quantity']    = quantity_new_ocr
                    position['entryPrice']  = entryPrice_new_ocr
                    ocr['executedQuantity'] = eq_reported
                    if '_cancelRetryAfter' in ocr and quantity_delta_unknown == 0:
                        # A subsequently confirmed fill may change the quantity
                        # after a failed cancellation. Follow that exact fill,
                        # then still require a later matching account snapshot.
                        ocr['_cancelRetryQuantity'] = quantity_new_ocr
                        ocr['_cancelRetryAfter'] = max(ocr['_cancelRetryAfter'], ocr_result.get('resultReceivalTime', 0))

                elif quantity_delta_filled != 0:
                    func_log(message = (f"A Fill Could Not Be Recorded For {lID}-{symbol} Due To An Unavailable Average Price. Manual Check Advised.\n"
                                        f" * Q_Delta - Filled: {auxiliaries.floatToString(number = quantity_delta_filled, precision = precisions['quantity'])}\n"
                                        f" * OCR: {func_gfOCRs(ocr = ocr)}"), 
                             logType = 'Warning', 
                             color   = 'light_red')

                #[3-1-2-2]: OCR Handler Determination
                if   ocr['status'] in ('RESTING', 'CANCELING'):                      ocrHandler = ('WAIT',       ocr['status'])
                elif ocr['status'] == 'SETTLED':
                    if quantity_unfilled == 0:                                       ocrHandler = ('TERMINATE',  'COMPLETION')
                    else:
                        if ocr_orderParams['type'] == 'LIMIT':                       ocrHandler = ('TERMINATE',  'PARTIALCOMPLETION')
                        elif ocr['nAttempts'] < _TRADE_MAXIMUMOCRGENERATIONATTEMPTS: ocrHandler = ('REGENERATE', 'PARTIALCOMPLETION')
                        else:                                                        ocrHandler = ('TERMINATE',  'LIMITREACHED_PC')
                elif ocr['status'] == 'CANCELLED':                                   ocrHandler = ('TERMINATE',  'CANCELLED')
                else:                                                                ocrHandler = ('TERMINATE',  'UNKNOWNSTATE')

            #[3-1-3]: Cancellation Request Failed, Re-Attempt Cancellation
            elif ocr_result['requestType'] == 'CANCEL' and ocr_result['failType'] != 'ORDERSTATEUNKNOWN':
                ocrHandler = ('TERMINATE', 'CANCEL_FAILED_RETRY')

            #[3-1-4]: Order State Unknown - Regeneration Could Duplicate A Live Order
            elif ocr_result['failType'] == 'ORDERSTATEUNKNOWN':
                ocrHandler = ('TERMINATE', 'ORDERSTATEUNKNOWN')

            # A colliding ID can refer to an existing live order; never submit a new ID automatically.
            elif ocr_result['failType'] == 'DUPLICATECLIENTORDERID':
                ocrHandler = ('TERMINATE', 'DUPLICATECLIENTORDERID')

            #[3-1-5]: Last Result Failed, Can Still Regenerate
            elif ocr['nAttempts'] < _TRADE_MAXIMUMOCRGENERATIONATTEMPTS:
                ocrHandler = ('REGENERATE', 'REJECTED')

            #[3-1-6]: Last Result Failed, Can No Longer Regenerate
            else:
                ocrHandler = ('TERMINATE', 'LIMITREACHED_RJ')

            #[3-1-7]: Disruption Detected, Terminate
            if quantity_delta_unknown != 0 and ocrHandler[0] in ('REGENERATE', 'WAIT'): 
                ocrHandler = ('TERMINATE', 'UNKNOWNTRADEDETECTED')  #Terminate on Disruption

            if (self.__accountType == ACCOUNT_TYPE_ACTUAL and ocr['forceClearRID'] is None
                    and (not self.__tradeStatus or self.__accountControlRequest is not None)
                    and ocrHandler[0] == 'REGENERATE'):
                ocrHandler = ('TERMINATE', 'MASTERTRADESTOPPED')

            failureKind = self.__creationFailureKind(ocr_result.get('failType'), self.__accountType)
            if not ocr_result.get('result') and ocr_result.get('requestType') == 'CREATE':
                if failureKind == 'uncertain':
                    ocrHandler = ('TERMINATE', 'ORDERSTATEUNKNOWN')
                elif failureKind == 'not_submitted':
                    ocrHandler = ('TERMINATE', 'NOTSUBMITTED')

            if ocr.get('strategyID') == 'two_symbol_measurement':
                guard = self.__measurementControl()
                paper_random = (self.__measurementPaperEnabled() and
                    ocr_result.get('result') is False and ocr_result.get('failType') == 'VIRTUALRANDOM' and
                    ocr_result.get('requestType') in ('CREATE', 'CANCEL') and quantity_delta_unknown == 0)
                paper_cancel_retry = paper_random and ocr_result.get('requestType') == 'CANCEL'
                terminal_partial = (self.__measurementPaperEnabled() and quantity_delta_unknown == 0
                    and self.__clearResidual(ocr, ocr_result, quantity_new, precisions['quantity']) is not None
                    and self.__getMatchingOrderResult(dict(ocr_result, localID=lID, positionSymbol=symbol),
                                                     ocr, allowCanceled=True) is not None)
                paper_clear_retry = (ocr.get('logicSource') == 'CLEAR' and quantity_new > 0 and
                    (paper_random and ocr_result.get('requestType') == 'CREATE' or terminal_partial))
                if (quantity_delta_unknown != 0 or ocrHandler[1] in
                        ('ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID', 'UNKNOWNSTATE', 'UNKNOWNTRADEDETECTED') or
                        (not ocr_result.get('result') and ocr_result.get('failType') not in ('ORDERREJECTED',)
                         and not paper_random)):
                    guard.lock('order_or_position_uncertain')
                if ocrHandler[0] == 'REGENERATE':
                    ocrHandler = ('TERMINATE', ocrHandler[1])
                if paper_cancel_retry:
                    ocr['_measurementCancelRetryAfter'] = time.time()
                    ocrHandler = ('WAIT', 'RESTING')
                if paper_clear_retry and not guard.uncertain:
                    allowed = guard.retry_clear(time.time(), symbol, quantity_new, _TRADE_MAXIMUMOCRGENERATIONATTEMPTS)
                    if self.__diagnostics.enabled():
                        episode = getattr(self, '_Account__measurementClearDiagnostics', {}).get(symbol)
                        tags = dict(trace=self.__orderDiagnosticTrace(ocr, symbol), symbol=symbol, stage='clear',
                                    reason=ocr_result.get('failType') or 'terminal_partial')
                        self.__diagnostics.observe('measurement_clear_attempts', guard.clear_attempts.get(symbol, 0), **tags)
                        if allowed:
                            self.__diagnostics.observe('order_retry', guard.clear_attempts.get(symbol, 0)+1, **tags)
                        elif episode is not None and not episode.get('retryLimit'):
                            episode['retryLimit'] = True
                            self.__diagnostics.incident('order_retry_limit', **tags)
                        if episode is not None and not episode.get('incomplete'):
                            episode['incomplete'] = True
                            self.__diagnostics.incident('clear_incomplete', **tags)
                elif (ocr.get('logicSource') == 'CLEAR' and ocrHandler[0] == 'TERMINATE' and
                      ocrHandler[1] != 'COMPLETION' and not ocr_result.get('result')):
                    guard.lock('clear_incomplete')

            # Only the retained reduce-only CLEAR can retry. The safety state
            # outlives OCR termination, strategy calls and configuration changes.
            if (self.__automatedClear(ocr)
                    and not (self.__measurementPaperEnabled() and ocr.get('strategyID') == 'two_symbol_measurement')
                    and ocrHandler[0] in ('TERMINATE', 'REGENERATE')):
                residual = self.__clearResidual(ocr, ocr_result, quantity_new, precisions['quantity'])
                matched = self.__getMatchingOrderResult(dict(ocr_result, localID=lID, positionSymbol=symbol),
                                                       ocr, allowCanceled=True)
                confirmedTerminal = (matched is not None and matched['status'] in
                                     ('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'))
                snapshot = getattr(self, '_Account__orderSnapshot', None)
                stopped = (not self.__tradeStatus or not position['tradeStatus']
                           or getattr(self, '_Account__accountControlRequest', None) is not None
                           or ocr.get('tradeConfigurationCode') != position.get('tradeConfigurationCode')
                           or position.get('_marginTypeControlRequest') is not None
                           or position.get('_leverageControlRequest') is not None)
                uncertain = (ocr.get('strategyID') == 'two_symbol_measurement' and self.__measurementControl().uncertain)
                rejected = self.__clearRejectionQuantity(ocr, ocr_result, quantity_new, self.__accountType)
                definiteFailure = (ocr_result.get('result') is False and ocr_result.get('requestType') == 'CREATE'
                                   and failureKind in ('rejected', 'not_submitted'))
                outcomeKnown = confirmedTerminal or definiteFailure
                retryQuantity = residual if residual is not None and matched is not None else (
                    rejected if not ocr_result.get('result') or matched is not None else None)
                state = self.__trackClearSafety(symbol, ocr, pending=False,
                    uncertain=not outcomeKnown or quantity_delta_unknown != 0,
                    incomplete=quantity_new != 0)
                if quantity_new == 0:
                    ocr.pop('_clearAwaitingSnapshot', None)
                elif (retryQuantity is not None and quantity_delta_unknown == 0 and position['quantity'] == quantity_new
                        and not stopped and not uncertain and not ocr.get('_orderUncertain')
                        and ocr_orderParams['side'] == ('SELL' if quantity_new > 0 else 'BUY')
                        and ocr['nAttempts'] < _TRADE_MAXIMUMOCRGENERATIONATTEMPTS):
                    if (snapshot is not None and
                            self.__freshSnapshot(time.time(), snapshot['started'], snapshot['completed'], ocr_result['resultReceivalTime'])
                            and snapshot['quantities'].get(symbol) == quantity_new):
                        ocr.pop('_clearAwaitingSnapshot', None)
                        quantity_unfilled = retryQuantity
                        ocr['_retryReason'] = ocr_result.get('failType') or 'terminal_partial'
                        ocrHandler = ('REGENERATE', 'PARTIALCOMPLETION' if residual is not None else 'REJECTED')
                    else:
                        ocr['_clearAwaitingSnapshot'] = True
                        ocrHandler = ('WAIT', 'FRESH_SNAPSHOT')
                        if self.__diagnostics.enabled():
                            self.__diagnostics.observe('order_retry_blocked', trace=state['trace'], symbol=symbol,
                                                       stage='clear', reason='snapshot_unconfirmed')
                else:
                    ocr.pop('_clearAwaitingSnapshot', None)
                    if ocr['nAttempts'] >= _TRADE_MAXIMUMOCRGENERATIONATTEMPTS and outcomeKnown:
                        ocrHandler = ('TERMINATE', 'LIMITREACHED_PC' if residual is not None else 'LIMITREACHED_RJ')
                        if not state.get('retryLimit'):
                            state['retryLimit'] = True
                            self.__saveClearSafety(symbol)
                            if self.__diagnostics.enabled():
                                self.__diagnostics.incident('order_retry_limit', trace=state['trace'], symbol=symbol,
                                                            stage='clear', reason=ocr_result.get('failType') or 'terminal_incomplete')
                    elif not ocr_result.get('result') and failureKind != 'uncertain':
                        ocrHandler = ('TERMINATE', 'NOTSUBMITTED' if failureKind == 'not_submitted' else 'REJECTED')
                    elif confirmedTerminal:
                        ocrHandler = ('TERMINATE', 'MASTERTRADESTOPPED' if stopped else 'CLEAR_TERMINAL_INCOMPLETE')
                    else:
                        ocrHandler = ('TERMINATE', 'MASTERTRADESTOPPED' if stopped else 'CLEAR_UNCONFIRMED')
                if quantity_new != 0 and self.__diagnostics.enabled():
                    self.__diagnostics.observe('clear_incomplete', ocr['nAttempts'], trace=state['trace'], symbol=symbol,
                                               stage='clear', reason=ocr_result.get('failType') or ocrHandler[1])
                    if not ocr.get('_diagnosticClearIncomplete'):
                        ocr['_diagnosticClearIncomplete'] = True
                        self.__diagnostics.incident('clear_incomplete', trace=state['trace'], symbol=symbol,
                                                    stage='clear', reason=ocr_result.get('failType') or ocrHandler[1])

            if self.__diagnostics.enabled():
                self.__diagnostics.observe('order_lifecycle', ocr['nAttempts'], trace=self.__orderDiagnosticTrace(ocr, symbol),
                                           symbol=symbol, stage=ocrHandler[0], reason=ocrHandler[1])

            uncertainCreation = (not ocr_result.get('result') and ocr_result.get('requestType') == 'CREATE'
                and failureKind == 'uncertain')
            uncertainCancellation = (not ocr_result.get('result') and ocr_result.get('requestType') == 'CANCEL'
                and ocr_result.get('failType') in ('ORDERNOTFOUND', 'ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID'))
            if ((ocrHandler[1] in ('ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID', 'UNKNOWNSTATE', 'CLEAR_UNCONFIRMED')
                    or uncertainCreation or uncertainCancellation)
                    and ocr.get('tradeHandlerID') is not None and ocr.get('forceClearRID') is None
                    and not self.__manualSettlementConfirmed(symbol, quantity_new)):
                # Preserve normal OCR termination while retaining a symbol
                # lock and the original identity for authoritative recovery.
                firstUncertain = not ocr.get('_orderUncertain')
                ocr['_orderUncertain'] = True
                position['_uncertainOrder'] = ocr
                if firstUncertain and self.__diagnostics.enabled():
                    self.__diagnostics.incident('order_state_uncertain', trace=ocr.get('_diagnosticTrace'), symbol=symbol)

            #[3-1-8]: OCR Handling
            oh_type, oh_cause = ocrHandler
            #---[3-1-8-1]: Termination
            if oh_type == 'TERMINATE':  
                if ocr['status'] == 'RESTING':
                    self.__orderCreationRequest_cancel(symbol = symbol)
                    func_log(message = f"OCR Cancellation Requested For {lID}-{symbol} Before Termination.\n * OCR: {func_gfOCRs(ocr = ocr)}", logType = 'Update', color = 'light_blue')
                elif ocr['status'] == 'CANCELING':
                    pass # Already awaiting cancel response; prevent duplicate requests
                else:
                    self.__orderCreationRequest_terminate(symbol = symbol, quantity_new = quantity_new)
                    if   oh_cause == 'COMPLETION':           func_log(message = f"OCR Terminated For {lID}-{symbol} On Completion.\n * OCR: {func_gfOCRs(ocr = ocr)}",                                logType = 'Update',  color = 'green')
                    elif oh_cause == 'PARTIALCOMPLETION':    func_log(message = f"OCR Terminated For {lID}-{symbol} On Partial Completion.\n * OCR: {func_gfOCRs(ocr = ocr)}",                        logType = 'Update',  color = 'light_green')
                    elif oh_cause == 'CANCELLED':            func_log(message = f"OCR Terminated For {lID}-{symbol} On Cancellation.\n * OCR: {func_gfOCRs(ocr = ocr)}",                              logType = 'Update',  color = 'light_blue')
                    elif oh_cause == 'LIMITREACHED_PC':      func_log(message = f"OCR Terminated For {lID}-{symbol} On Partial Completion Limit Reach.\n * OCR: {func_gfOCRs(ocr = ocr)}",            logType = 'Update',  color = 'light_magenta')
                    elif oh_cause == 'LIMITREACHED_RJ':      func_log(message = f"OCR Terminated For {lID}-{symbol} On Rejection Limit Reach.\n * OCR: {func_gfOCRs(ocr = ocr)}",                     logType = 'Update',  color = 'light_magenta')
                    elif oh_cause == 'UNKNOWNTRADEDETECTED': func_log(message = f"OCR Terminated For {lID}-{symbol} On Interruption.\n * OCR: {func_gfOCRs(ocr = ocr)}",                              logType = 'Warning', color = 'light_magenta')
                    elif oh_cause == 'ORDERSTATEUNKNOWN':    func_log(message = f"OCR Terminated For {lID}-{symbol} On Unknown Order State. Manual Check Advised.\n * OCR: {func_gfOCRs(ocr = ocr)}", logType = 'Warning', color = 'light_red')
                    elif oh_cause == 'DUPLICATECLIENTORDERID': func_log(message = f"OCR Terminated For {lID}-{symbol} On Duplicate Client Order ID. Manual Check Advised.\n * OCR: {func_gfOCRs(ocr = ocr)}", logType = 'Warning', color = 'light_red')
                    else:                                    func_log(message = f"OCR Terminated For {lID}-{symbol} On Unhandled Cause: '{oh_cause}'.\n * OCR: {func_gfOCRs(ocr = ocr)}",             logType = 'Warning', color = 'light_red')

            #---[3-1-8-2]: Regeneration
            elif oh_type == 'REGENERATE': 
                self.__orderCreationRequest_regenerate(symbol = symbol, quantity_unfilled = quantity_unfilled)
                if   oh_cause == 'PARTIALCOMPLETION': func_log(message = f"OCR Regenerated For {lID}-{symbol} On Re-Attempt For Partial Completion.\n * OCR: {func_gfOCRs(ocr = ocr)}", logType = 'Update', color = 'light_blue')
                elif oh_cause == 'REJECTED':          func_log(message = f"OCR Regenerated For {lID}-{symbol} On Re-Attempt For Rejection.\n * OCR: {func_gfOCRs(ocr = ocr)}",          logType = 'Update', color = 'light_blue')

            #---[3-1-8-3]: Wait
            elif oh_type == 'WAIT':
                if oh_cause in ('RESTING', 'CANCELING'):
                    waiting = 'Resting Order' if oh_cause == 'RESTING' else 'Cancel Response'
                    message = f"OCR Waiting For {lID}-{symbol} On {waiting}."
                    if self.__coreLog.isEnabledFor('TRACE'):
                        message += f"\n * OCR: {func_gfOCRs(ocr = ocr)}"
                    func_log(message=message, logType='Update', color='light_blue')

        #---[3-2]: Unknown Trade
        if quantity_delta_unknown == 0:
            if position.get('_diagnosticReconciliationFailed') and self.__diagnostics.enabled():
                if position.pop('_diagnosticReconciliationFailed', False):
                    self.__diagnostics.recover('position_reconciliation', symbol=symbol)
        if quantity_delta_unknown != 0:
            if self.__diagnostics.enabled():
                self.__diagnostics.observe('position_reconciliation_mismatch', symbol=symbol, reason='unattributed_change')
                if not position.get('_diagnosticReconciliationFailed'):
                    position['_diagnosticReconciliationFailed'] = True
                    self.__diagnostics.incident('position_reconciliation', symbol=symbol)
            if symbol in ('XRPUSDT', 'RKLBUSDT') and self.__measurementConfigured():
                self.__measurementControl().lock('external_position_change')
            #[3-2-1]: Trade Log Save
            if   quantity_delta_unknown < 0: side = 'SELL'
            elif 0 < quantity_delta_unknown: side = 'BUY'
            tradeLog = {'timestamp':           time.time(),
                        'positionSymbol':      symbol,
                        'logicSource':         'UNKNOWN',
                        'requestComplete':     None,
                        'side':                side,
                        'quantity':            abs(quantity_delta_unknown),
                        'price':               None,
                        'profit':              None,
                        'tradingFee':          None,
                        'totalQuantity':       quantity_new,
                        'entryPrice':          entryPrice_new,
                        'walletBalance':       None,
                        'tradeControlTracker': trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])}
            self.__accountStorage.queueWrite(functionID     = 'addAccountTradeLog',
                                             functionParams = {'localID':  lID,
                                                               'tradeLog': tradeLog})
            self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                functionID     = 'onAccountUpdate', 
                                functionParams = {'updateType': 'NEW_TRADELOG', 'updatedContent': (lID, tradeLog)}, 
                                farrHandler    = None)

            #[3-2-2]: Update Periodic Report
            self.__updatePeriodicReport_onTrade(symbol      = symbol,
                                                side        = side,
                                                logicSource = 'UNKNOWN',
                                                profit      = None)

            #[3-2-3]: External Clearing Handling (Stop trading, assume the user is taking control / liquidation occurred)
            self.__trade_onAbruptClearing(symbol       = symbol, 
                                          clearingType = 'UNKNOWNTRADE')

            #[3-2-4]: Trade Handlers Clearing & Trade Control Initialization (In Case No Processing OCR Exists. Otherwise, in will be handlded along with the OCR)
            if ocr is None:
                position['_tradeHandlers'].clear()
                clearSafety = position['tradeControlTracker'].get('clearSafety')
                position['tradeControlTracker'] = trade_control_tracker.getInitializedTradeControlTracker()
                if clearSafety is not None:
                    position['tradeControlTracker']['clearSafety'] = clearSafety
                self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                                 functionParams = {'updates': [((lID, 'positions', symbol, 'tradeControlTracker'), trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])),]})
                
            #[3-2-5]: Console Print
            func_log(message = (f"Unknown Trade Detected For {lID}-{symbol}.\n"
                                f" * LogicSource: {tradeLog['logicSource']}\n"
                                f" * Side:        {tradeLog['side']}\n"
                                f" * Q_Delta:     {auxiliaries.floatToString(number = tradeLog['quantity'], precision = precisions['quantity'])}"), 
                     logType = 'Update', 
                     color   = 'light_blue')
        self.__recoverClearSafety(symbol, quantity_new)
        if quantity_new == 0 and self.__diagnostics.enabled():
            episodes = getattr(self, '_Account__measurementClearDiagnostics', None)
            snapshot = getattr(self, '_Account__orderSnapshot', None)
            if (episodes is not None and symbol in episodes and position['_orderCreationRequest'] is None
                    and position.get('_uncertainOrder') is None and snapshot is not None
                    and self.__freshSnapshot(time.time(), snapshot['started'], snapshot['completed'],
                                            episodes[symbol].get('after', time.time()))
                    and snapshot['quantities'].get(symbol) == 0
                    and not self.__measurementControl().uncertain):
                episode = episodes.pop(symbol)
                tags = dict(trace=episode['trace'], symbol=symbol, stage='clear', reason='confirmed_flat')
                if episode.get('incomplete'):
                    self.__diagnostics.recover('clear_incomplete', **tags)
                if episode.get('retryLimit'):
                    self.__diagnostics.recover('order_retry_limit', **tags)
    
    def __trade_checkConditionalExits(self, symbol, kline):
        #[1]: Instances
        position   = self.__positions[symbol]
        precisions = position['precisions']
        tc         = self.__tradeConfigurations_loaded.get(position['tradeConfigurationCode'], None)

        #[2]: System Status Check
        if not self.__tradeStatus or not position['tradeStatus'] or tc is None:
            return

        #[3]: Trade Handlers Determination
        tradeHandler_checkList = {'FSLIMMED': None,
                                  'FSLCLOSE': None}
        #---[3-1]: FSLIMMED
        fslImmed = tc['fullStopLossImmediate']
        if position['quantity'] != 0 and fslImmed is not None:
            #[3-1-1]: Holding SHORT
            if position['quantity'] < 0:
                price_FSL = round(position['entryPrice']*(1+fslImmed), precisions['price'])
                if price_FSL <= kline[KLINDEX_HIGHPRICE]: 
                    tradeHandler_checkList['FSLIMMED'] = 'BUY'

            #[3-1-2]: Holding LONG
            elif 0 < position['quantity']:
                price_FSL = round(position['entryPrice']*(1-fslImmed), precisions['price'])
                if kline[KLINDEX_LOWPRICE] <= price_FSL: 
                    tradeHandler_checkList['FSLIMMED'] = 'SELL'

        #---[3-2]: FSLCLOSE
        fslClose = tc['fullStopLossClose']
        if position['quantity'] != 0 and fslClose is not None and kline[KLINDEX_CLOSED]:
            #[3-2-1]: Holding SHORT
            if position['quantity'] < 0:
                price_FSL = round(position['entryPrice']*(1+fslClose), precisions['price'])
                if price_FSL <= kline[KLINDEX_CLOSEPRICE]: 
                    tradeHandler_checkList['FSLCLOSE'] = 'BUY'

            #[3-2-2]: Holding LONG
            elif 0 < position['quantity']:
                price_FSL = round(position['entryPrice']*(1-fslClose), precisions['price'])
                if kline[KLINDEX_CLOSEPRICE] <= price_FSL: 
                    tradeHandler_checkList['FSLCLOSE'] = 'SELL'

        #[4]: Trade Handlers Determination
        tradeHandler = None
        if   tradeHandler_checkList['FSLIMMED'] is not None: tradeHandler = 'FSLIMMED'
        elif tradeHandler_checkList['FSLCLOSE'] is not None: tradeHandler = 'FSLCLOSE'

        #[5]: Finally
        position_ths = position['_tradeHandlers']
        if tradeHandler is not None:
            #[5-1]: Add Trade Handler
            th = {'type':              tradeHandler, 
                  'side':              tradeHandler_checkList[tradeHandler],
                  'tefVal':            None,
                  'timestamp':         kline[KLINDEX_OPENTIME],
                  'id':                None,
                  'generationTime_ns': time.time_ns(),
                  'suspendedTime_ns':  0}
            position_ths.append(th)
            #[5-2]: Logging
            self.__logger(message = (f"[{self.__localID}-{symbol}] A Trade Handler Generated.\n"
                                     f" * type:              {th['type']}\n"
                                     f" * side:              {th['side']}\n"
                                     f" * tefVal:            {th['tefVal']}\n"
                                     f" * timestamp:         {th['timestamp']}\n"
                                     f" * id:                {th['id']}\n"
                                     f" * generationTime_ns: {th['generationTime_ns']}\n"
                                     f" * suspendedTime_ns:  {th['suspendedTime_ns']}"
                                    ),
                          logType = 'Update',
                          color   = 'light_cyan')
    
    def __trade_onAbruptClearing(self, symbol, clearingType):
        #[1]: Instances
        lID         = self.__localID
        position    = self.__positions[symbol]
        acrs        = position['abruptClearingRecords']
        t_current_s = int(time.time())
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Record Update
        #---[2-1]: New Record
        acr = (t_current_s, clearingType)
        acrs.append(acr)

        #---[2-2]: Expired Removal
        t_expired_s = t_current_s-86400*30
        while acrs[0][0] <= t_expired_s: 
            acrs.popleft()

        #[3]: Trade Stop Evaluation
        if   clearingType in ('FSLIMMED', 'FSLCLOSE'): tradeStop = position['stopTradeOnFSL']
        elif clearingType == 'UNKNOWNTRADE':           tradeStop = position['stopTradeOnUnknownTrade']
        else:                                          tradeStop = True

        #[4]: Announcement
        if tradeStop:
            position['tradeStatus'] = False
            func_sendPRDEDIT(targetProcess = 'GUI', 
                             prdAddress    = ('ACCOUNTS', lID, 'positions', symbol, 'tradeStatus'), 
                             prdContent    = False)
            func_sendFAR(targetProcess  = 'GUI',
                         functionID     = 'onAccountUpdate',
                         functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (lID, symbol, 'tradeStatus')},   
                         farrHandler    = None)
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': [((lID, 'positions', symbol, 'tradeStatus'), False)]})
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((lID, 'positions', symbol, 'abruptClearingRecords'), acrs.copy())]})

        #[5]: Logging
        if   clearingType in ('FSLIMMED', 'FSLCLOSE'): causeStr = "A Full Stop Loss"
        elif clearingType == 'UNKNOWNTRADE':           causeStr = "An Unknown Trade"
        else:                                          causeStr = "An Abrupt Clearing"
        if tradeStop:
            self.__logger(message = (f"{causeStr} Was Triggered For {lID}-{symbol}. The Position Trade Status Has Been Turned Off.\n"
                                     f" * Clearing Type: {clearingType}\n"
                                     f" * Records (30d): {len(acrs)}"),
                          logType = 'Warning',
                          color   = 'light_magenta')
        else:
            self.__logger(message = (f"{causeStr} Was Triggered For {lID}-{symbol}. Trading Continues As Configured.\n"
                                     f" * Clearing Type: {clearingType}\n"
                                     f" * Records (30d): {len(acrs)}"),
                          logType = 'Update',
                          color   = 'light_magenta')
    




    #<System>
    def __logger(self, message, logType, color):
        if not self.__tmConfig[f'print_{logType}']:
            return
        if logType == 'Update' and '\n' in message:
            summary, _, detail = message.partition('\n')
            if self.__coreLog.isEnabledFor('TRACE'):
                self.__coreLog.trace(summary + '\n' + detail)
            message = summary
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        msg      = f"[TRADEMANAGER-ACCOUNTWORKER-{time_str}] {message}"
        print(termcolor.colored(msg, color))
    #Internal Handlers END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #External Handlers ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #<System Response>
    def onNewCurrency(self, symbol):
        #[1]: Instances
        lID      = self.__localID
        currency = self.__currencies[symbol]
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Quote Asset Check
        if currency['quoteAsset'] not in _ACCOUNT_READABLEASSETS:
            return

        #[3]: New Position Formatting
        self.__formatNewPosition(symbol       = symbol, 
                                 contractType = currency['contractType'],
                                 quoteAsset   = currency['quoteAsset'], 
                                 precisions   = currency['precisions'])
        position_copy = self.__positions[symbol].copy()

        #[4]: DB Update Request        
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((lID, 'positions', symbol, '#NEW#'), position_copy)]})
        
        #[5]: Announce New Position
        func_sendPRDEDIT(targetProcess = 'GUI', 
                         prdAddress    = ('ACCOUNTS', lID, 'positions', symbol), 
                         prdContent    = position_copy)
        func_sendFAR(targetProcess  = 'GUI', 
                     functionID     = 'onAccountUpdate', 
                     functionParams = {'updateType': 'UPDATED_POSITION_ADDED', 
                                       'updatedContent': (lID, symbol)}, 
                     farrHandler    = None)
        
    def onKlineStreamReceival(self, symbol, kline):
        #[1]: Position Check
        position = self.__positions.get(symbol, None)
        quantity = None if position is None else position['quantity']
        if quantity is None or quantity == 0:
            return
        
        #[2]: Kline Validity Check
        if (kline[KLINDEX_OPENPRICE]  is None or 
            kline[KLINDEX_HIGHPRICE]  is None or
            kline[KLINDEX_LOWPRICE]   is None or
            kline[KLINDEX_CLOSEPRICE] is None or
            kline[KLINDEX_CLOSED]     is None):
            return

        #[3]: Conditional Exists Check
        self.__trade_checkConditionalExits(symbol = symbol, kline = kline)
                
    def onTradeConfigurationAdd(self, tradeConfigurationCode):
        #[1]: Instances
        lID       = self.__localID
        positions = self.__positions
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Position Trade Configurations Check
        for symbol, position in positions.items():
            #[2-1]: Trade Configuration Code Check
            if position['tradeConfigurationCode'] != tradeConfigurationCode:
                continue

            #[2-2]: Previous Tradability & Traded Status Check
            pos_prevs = {'tradable':             position['tradable'],
                         'tradeStatus':          position['tradeStatus'],
                         'weightedAssumedRatio': position['weightedAssumedRatio']}
            
            #[2-3]: Trade Configuration Registration
            self.__registerPositionTradeConfiguration(symbol = symbol, tradeConfigurationCode = tradeConfigurationCode)
            self.__checkPositionTradability(symbol = symbol)
            tc = self.__tradeConfigurations_loaded[position['tradeConfigurationCode']]
            position['weightedAssumedRatio'] = position['assumedRatio']*tc['leverage']

            #[2-4]: Updated Position Data Announcement
            for dType, val_prev in pos_prevs.items():
                val_new = position[dType]
                if val_new == val_prev:
                    continue
                func_sendPRDEDIT(targetProcess = 'GUI', 
                                 prdAddress    = ('ACCOUNTS', lID, 'positions', symbol, dType), 
                                 prdContent    = val_new)
                func_sendFAR(targetProcess  = 'GUI',
                             functionID     = 'onAccountUpdate', 
                             functionParams = {'updateType':     'UPDATED_POSITION', 
                                               'updatedContent': (lID, symbol, dType)}, 
                             farrHandler    = None)

    def onCurrencyAnalysisAdd(self, currencyAnalysisCode):
        #[1]: Instances
        lID = self.__localID
        cas = self.__currencyAnalyses
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[2]: Symbol & Position
        symbol = cas.getCurrencyAnalysisSymbol(code = currencyAnalysisCode)

        #[3]: Position Check
        position = self.__positions[symbol]
        if position['currencyAnalysisCode'] != currencyAnalysisCode:
            return
        pos_prevs = {'tradable':    position['tradable'],
                     'tradeStatus': position['tradeStatus']}
        
        #[4]: Register Currency Analysis & Check Tradability
        self.__registerPositionToCurrencyAnalysis(symbol = symbol, currencyAnalysisCode = currencyAnalysisCode)
        self.__checkPositionTradability(symbol = symbol)

        #[5]: Update Tradability & Announce
        for dType, val_prev in pos_prevs.items():
            val_new = position[dType]
            if val_new == val_prev:
                continue
            func_sendPRDEDIT(targetProcess = 'GUI', 
                             prdAddress    = ('ACCOUNTS', lID, 'positions', symbol, dType), 
                             prdContent    = val_new)
            func_sendFAR(targetProcess  = 'GUI',
                         functionID     = 'onAccountUpdate', 
                         functionParams = {'updateType':     'UPDATED_POSITION', 
                                           'updatedContent': (lID, symbol, dType)}, 
                         farrHandler    = None)
        
    def onPositionControlRequestsResponse(self, functionResult, requestID):
        #[1]: Response Handling
        self.__onPositionControlResponse(functionResult = functionResult,
                                         requestID      = requestID)

    def onAnalysisGeneration(self, currencyAnalysisCode, symbol, linearizedAnalysis):
        #[1]: Currency Analysis Code Check
        position = self.__positions[symbol]
        if position['currencyAnalysisCode'] != currencyAnalysisCode:
            if self.__diagnostics.enabled():
                paper_timing.skip(self.__localID, symbol, (linearizedAnalysis or {}).get('OPENTIME'), 'configuration_mismatch',
                                  currentPrice=position.get('currentPrice'), closePrice=(linearizedAnalysis or {}).get('KLINE_CLOSEPRICE'))
            return
        
        #[2]: Position Trade Status Check
        if not position['tradeStatus']:
            if self.__diagnostics.enabled():
                paper_timing.skip(self.__localID, symbol, (linearizedAnalysis or {}).get('OPENTIME'), 'position_stopped',
                                  currentPrice=position.get('currentPrice'), closePrice=(linearizedAnalysis or {}).get('KLINE_CLOSEPRICE'))
            return

        #[3]: Update Linearized Analyses Buffer
        position_las = position['_linearizedAnalyses']
        timing = self.__paperTimingEnabled()
        if timing and linearizedAnalysis is None:
            paper_timing.reset(self.__localID, symbol)
        if linearizedAnalysis is None:
            if position_las is None:
                position['_linearizedAnalyses'] = deque()
            else:
                position_las.clear()
        elif position_las is None:
            count = position.get('_analysisHistorySize', DEFAULT_ANALYSIS_HISTORY_SIZE)
            position_las = self.__currencyAnalyses.getLinearizedAnalysis(code = position['currencyAnalysisCode'], count = count)
            if count == 0:
                position_las.append(linearizedAnalysis)
            position['_linearizedAnalyses'] = position_las
        else:
            position_las.append(linearizedAnalysis)
        if timing and linearizedAnalysis is not None:
            paper_timing.enqueue(self.__localID, symbol, linearizedAnalysis)





    #<Getters>
    def isVirtual(self):
        return (self.__accountType == ACCOUNT_TYPE_VIRTUAL)

    def getPaperStrategyEvaluation(self, symbol):
        if (getattr(self, '_Account__accountType', None) != ACCOUNT_TYPE_VIRTUAL or
            getattr(self, '_Account__localID', None) not in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')):
            return None
        evaluation = getattr(self, '_Account__paperStrategyEvaluations', {}).get(symbol)
        return None if evaluation is None else {key: evaluation[key] for key in ('configuration', 'timestamp', 'evaluatedAt')}

    def getStrategyEvaluation(self, symbol):
        evaluation = getattr(self, '_Account__strategyEvaluations', {}).get(symbol)
        return None if evaluation is None else evaluation.copy()

    def getDiagnosticStatus(self, symbols = None, periodic = False):
        positions = self.__positions
        selected = tuple(positions) if symbols is None else tuple(s for s in symbols if s in positions)
        rows = {}
        unconfigured = 0
        for symbol in selected:
            position = positions[symbol]
            configuration = self.__tradeConfigurations_loaded.get(position.get('tradeConfigurationCode')) or {}
            evaluation = self.getStrategyEvaluation(symbol)
            idle = (not position.get('currencyAnalysisCode') and not configuration and
                    not position.get('tradeConfigurationCode') and not position.get('tradeStatus') and
                    not position.get('tradable') and not position.get('allocatedBalance') and
                    not position.get('quantity') and not position.get('openOrderInitialMargin') and
                    position.get('_openOrderFirstDetected_ns') is None and
                    not position.get('_linearizedAnalyses') and not position.get('_tradeHandlers') and
                    position.get('_orderCreationRequest') is None and position.get('_uncertainOrder') is None and
                    position.get('tradeControlTracker', {}).get('clearSafety') is None and evaluation is None and
                    position.get('_marginTypeControlRequest') is None and position.get('_leverageControlRequest') is None)
            if idle:
                unconfigured += 1
                if periodic:
                    continue
            rows[symbol] = {'tradeStatus': position.get('tradeStatus'),
                            'code': position.get('currencyAnalysisCode'),
                            'strategyType': configuration.get('strategyType'),
                            'teff_functionType': configuration.get('teff_functionType'),
                            'hasCurrentPrice': position.get('currentPrice') is not None,
                            'analysisQueueDepth': len(position.get('_linearizedAnalyses') or ()),
                            'handlerQueueDepth': len(position.get('_tradeHandlers') or ())}
            rows[symbol]['handlerCount'] = getattr(self, '_Account__strategyHandlerCounts', {}).get(symbol)
            rows[symbol].update(orderPending=position.get('_orderCreationRequest') is not None,
                                 orderUncertain=position.get('_uncertainOrder') is not None,
                                 clearPending=position.get('tradeControlTracker', {}).get('clearSafety') is not None)
            rows[symbol]['evaluation'] = (None if evaluation is None else
                                          {**{key: evaluation[key] for key in ('timestamp', 'evaluatedAt')},
                                           'expired': evaluation.get('expired', False)})
        return {'worker': 'a'+self.__diagnostics.trace_id('account', self.__localID),
                'virtual': self.isVirtual(), 'tradeStatus': self.__tradeStatus, 'positions': rows,
                'omittedSymbolCount': 0, 'totalSymbolCount': len(selected), 'unconfiguredSymbolCount': unconfigured}

    def verifyPassword(self, password):
        #[1]: Password Check
        verified = bcrypt.checkpw(password.encode(encoding = "utf-8"), self.__hashedPassword)

        #[2]: Result Return
        return verified

    def getAccountDescription(self):
        ad_assets    = {assetName: asset.copy()    for assetName, asset    in self.__assets.items()}
        ad_positions = {symbol:    position.copy() for symbol,    position in self.__positions.items()}
        accountDescription = {'accountType':    self.__accountType,
                              'buid':           self.__buid,
                              'hashedPassword': self.__hashedPassword,
                              'assets':         ad_assets,
                              'positions':      ad_positions,
                              'status':         self.__status,
                              'tradeStatus':    self.__tradeStatus}
        return accountDescription
    
    def getActivationResult(self):
        #[1]: Get Result Buffer
        rb = self.__binanceInstanceGeneration_result

        #[2]: Reset Result Buffer
        self.__binanceInstanceGeneration_result = None

        #[3]: Return Result
        return rb

    def getActivationRequestID(self):
        return self.__binanceInstanceGeneration_rID

    def cancelActivationRequest(self):
        self.__binanceInstanceGeneration_rID = None
        self.__binanceInstanceGeneration_result = None

    def acceptVerifiedActivation(self):
        if (self.__accountType != ACCOUNT_TYPE_ACTUAL or self.__status != ACCOUNT_STATUS_INACTIVE or
                self.__tradeStatus is not False or self.__binanceInstanceGeneration_rID is not None or
                self.__accountControlRequest is not None):
            raise ValueError('Invalid Verified Activation State')
        self.__status = ACCOUNT_STATUS_ACTIVE
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI',
                                prdAddress = ('ACCOUNTS', self.__localID, 'status'), prdContent = ACCOUNT_STATUS_ACTIVE)
        self.__ipcA.sendFAR(targetProcess = 'GUI', functionID = 'onAccountUpdate',
                            functionParams = {'updateType': 'UPDATED_STATUS', 'updatedContent': self.__localID},
                            farrHandler = None)





    #<System Control>
    def remove(self, password):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        #[2]: Ongoing Requests Check
        if self.__binanceInstanceGeneration_rID is not None:
            return {'result':  False, 
                    'message': "Ongoing Request: Binance Instance Generation"}
        if self.__accountControlRequest is not None or self.__accountControlResult is not None:
            return {'result': False, 'message': "Ongoing Account Control Request"}
        if self.__accountType == ACCOUNT_TYPE_ACTUAL:
            return self.__beginAccountControl(newStatus = False, operation = 'REMOVEACCOUNT',
                                              cancelOrders = self.__tradeStatus or self.__tradeStatusClearRequired)
        for symbol, position in self.__positions.items():
            if position['_marginTypeControlRequest'] is not None:
                return {'result':  False, 
                        'message': "Ongoing Request: Margin Type Control"}
            elif position['_leverageControlRequest'] is not None:
                return {'result':  False, 
                        'message': "Ongoing Request: Leverage Control"}
            elif position['_orderCreationRequest'] is not None:
                return {'result':  False, 
                        'message': "Ongoing Request: Order Creation"}
        
        self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI',
                            functionID     = 'removeAccountInstance',
                            functionParams = {'localID': self.__localID},
                            farrHandler    = None)
        self.__removeAccountData()
        return {'result': True, 'message': None}

    def __removeAccountData(self):
        for symbol in self.__positions:
            self.__unregisterPositionFromCurrencyAnalysis(symbol = symbol)
            self.__unregisterPositionTradeConfiguration(symbol   = symbol)
        self.__accountStorage.queueWrite(functionID     = 'removeAccountDescription',
                                         functionParams = {'localID': self.__localID})

    def activate(self, password, encryption, apiKey, secretKey):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}
        
        if self.__accountControlRequest is not None or self.__accountControlResult is not None:
            return {'result': False, 'message': "Ongoing Account Control Request"}

        #[2]: Type Check
        if self.__status == ACCOUNT_STATUS_ACTIVE:
            return {'result':  False, 
                    'message': "Already Activated"}
        
        #[3]: Requested Check
        if self.__binanceInstanceGeneration_rID is not None:
            return {'result':  False, 
                    'message': "Ongoing Request"}
        
        #[4]: Result Buffer Retrieval Check
        if self.__binanceInstanceGeneration_result is not None:
            return {'result':  False, 
                    'message': "Result Buffer Not Retrieved"}

        #[5]: Decryption
        if encryption is not None:
            try:
                kdf = Scrypt(salt   = base64.b64decode(encryption['salt_b64']), 
                             length = 32, 
                             n      = encryption['scrypt_n'], 
                             r      = encryption['scrypt_r'], 
                             p      = encryption['scrypt_p'])
                fernet_key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
                cipher    = Fernet(fernet_key)
                apiKey    = cipher.decrypt(apiKey.encode()).decode()
                secretKey = cipher.decrypt(secretKey.encode()).decode()
            except Exception as e:
                return {'result':  False, 
                        'message': f"Decryption Failed: {str(e)}"}

        #[6]: Binance Account Instance Generation Request
        dispatchID = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI', 
                                         functionID     = 'generateAccountInstance', 
                                         functionParams = {'localID':   self.__localID,
                                                           'uid':       self.__buid,
                                                           'apiKey':    apiKey,
                                                           'secretKey': secretKey},
                                         farrHandler    = self.__farr_onBinanceInstanceGenerationRequestResponse)
        self.__binanceInstanceGeneration_rID = dispatchID

        #[7]: Result Return
        return {'result':  True, 
                'message': None}

    def deactivate(self, password):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}
        
        #[2]: Type Check
        if self.__status == ACCOUNT_STATUS_INACTIVE:
            return {'result':  False, 
                    'message': "Already Deactivated"}
        
        #[3]: Requested Check
        if self.__binanceInstanceGeneration_rID is not None:
            return {'result':  False, 
                    'message': "Ongoing Request"}
        
        #[4]: Result Buffer Retrieval Check
        if self.__binanceInstanceGeneration_result is not None:
            return {'result':  False, 
                    'message': "Result Buffer Not Retrieved"}
        
        if self.__accountControlRequest is not None or self.__accountControlResult is not None:
            return {'result': False, 'message': "Ongoing Account Control Request"}
        if self.__accountType == ACCOUNT_TYPE_ACTUAL:
            return self.__beginAccountControl(newStatus = False, operation = 'DEACTIVATEACCOUNT',
                                              cancelOrders = self.__tradeStatus or self.__tradeStatusClearRequired)
        self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI',
                            functionID     = 'removeAccountInstance',
                            functionParams = {'localID': self.__localID},
                            farrHandler    = None)
        self.__deactivateAccountData()
        return {'result': True, 'message': None}

    def __deactivateAccountData(self):
        self.__status = ACCOUNT_STATUS_INACTIVE
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI',
                                prdAddress    = ('ACCOUNTS', self.__localID, 'status'),
                                prdContent    = ACCOUNT_STATUS_INACTIVE)
        self.__ipcA.sendFAR(targetProcess  = 'GUI',
                            functionID     = 'onAccountUpdate',
                            functionParams = {'updateType':     'UPDATED_STATUS',
                                              'updatedContent': self.__localID},
                            farrHandler    = None)

    def update(self, assets, positions, measurementCompletedAt = None, measurementStartedAt = None):
        diagnosticStarted_ns = time.perf_counter_ns() if self.__diagnostics.enabled() else None
        if self.__paperTimingEnabled():
            paper_timing.update(self.__localID)
        #[1]: Instances
        currencies = self.__currencies

        #[2]: Preprocess Assets And Positions Data For Internal Update
        assets_pp    = {}
        positions_pp = {}
        #---[2-1]: Assets
        for asset in assets:
            #[2-1-1]: Asset Check
            assetName = asset['asset']
            if assetName not in _ACCOUNT_READABLEASSETS:
                continue

            #[2-1-2]: Wallet, Cross
            mb = asset['marginBalance']
            wb = asset['walletBalance']
            ab = asset['availableBalance']
            if mb is None: continue
            if wb is None: continue
            if ab is None: continue

            #[2-1-3]: Finally
            assets_pp[assetName] = {'marginBalance':      float(mb),
                                    'walletBalance':      float(wb),
                                    'crossWalletBalance': float(asset['crossWalletBalance']),
                                    'availableBalance':   float(ab)}

        #---[2-2]: Positions
        for position in positions:
            #[2-2-1]: Symbol Check
            symbol   = position['symbol']
            currency = currencies.get(symbol, None)
            if currency is None:
                continue

            #[2-2-2]: Quote Asset Check
            if currency['quoteAsset'] not in _ACCOUNT_READABLEASSETS:
                continue

            #[2-2-3]: Entry Price
            ep = position['entryPrice']
            if ep is not None: ep = float(ep)
            if ep == 0:        ep = None

            #[2-2-4]: Position Initial Margin, Maintenance Margin, Unrealized PNL
            pim  = position['positionInitialMargin']
            mm   = position['maintMargin']
            uPNL = position['unrealizedProfit']
            if pim  is None: continue
            if mm   is None: continue
            if uPNL is None: continue

            #[2-2-5]: Finally
            positions_pp[symbol] = {'quantity':               float(position['positionAmt']),
                                    'entryPrice':             ep,
                                    'leverage':               int(position['leverage']),
                                    'isolated':               bool(position['isolated']),
                                    'isolatedWalletBalance':  float(position['isolatedWallet']),
                                    'openOrderInitialMargin': float(position['openOrderInitialMargin']),
                                    'positionInitialMargin':  float(pim),
                                    'maintenanceMargin':      float(mm),
                                    'unrealizedPNL':          float(uPNL)}
                    
        #[3]: Update the account using the imported data
        orderSnapshotStartedAt, orderSnapshotCompletedAt = measurementStartedAt, measurementCompletedAt
        if self.__accountType == ACCOUNT_TYPE_VIRTUAL:
            # This account is updated directly from the in-process virtual server.
            orderSnapshotStartedAt = orderSnapshotCompletedAt = time.time()
            if self.__measurementPaperEnabled():
                measurementStartedAt = measurementCompletedAt = orderSnapshotCompletedAt
        if (type(measurementStartedAt) not in (int, float) or
                type(measurementCompletedAt) not in (int, float) or
                not 0 <= measurementCompletedAt-measurementStartedAt <= 10):
            measurementCompletedAt = None
        self.__measurementCompletedAt = measurementCompletedAt
        snapshotQuantities = {}
        currentPositions = self.__positions
        for symbol, row in positions_pp.items():
            current = currentPositions[symbol]
            if (current.get('_orderCreationRequest') is not None or current.get('_uncertainOrder') is not None
                    or current['tradeControlTracker'].get('clearSafety') is not None):
                snapshotQuantities[symbol] = row['quantity']
        self.__orderSnapshot = {'started': orderSnapshotStartedAt, 'completed': orderSnapshotCompletedAt,
                                'quantities': snapshotQuantities}
        ownTimingRound = diagnosticStarted_ns is not None and not paper_timing.has_round(self.__localID)
        if ownTimingRound:
            paper_timing.begin(self.__localID, diagnosticStarted_ns, diagnosticStarted_ns, diagnosticStarted_ns, (),
                               legacy=self.__legacyPaperTimingEnabled(), timer=False)
            paper_timing.update(self.__localID)
        try:
            self.__update(assets = assets_pp, positions = positions_pp)
        finally:
            if ownTimingRound:
                paper_timing.end(self.__localID)
    
    def setAccountTradeStatus(self, password, newStatus):
        #[1]: Password & Status Check
        if not self.verifyPassword(password = password):
            return {'result': False, 'message': "Invalid Password"}
        if type(newStatus) is not bool:
            return {'result': False, 'message': "Invalid Trade Status"}
        control = self.__accountControlRequest
        if (control is not None and control['operation'] == 'SETACCOUNTTRADESTATUS'
                and control['newStatus'] and not newStatus):
            control['newStatus'] = False
            self.__announceAccountTradeStatus(False)
            return {'result': True, 'message': None, 'pending': True, 'superseded': True}
        if control is not None or self.__accountControlResult is not None:
            return {'result': False, 'message': "Ongoing Account Control Request"}
        if self.__accountType == ACCOUNT_TYPE_ACTUAL:
            if newStatus == self.__tradeStatus and not self.__tradeStatusClearRequired:
                return {'result': True, 'message': None}
            if self.__status != ACCOUNT_STATUS_ACTIVE:
                return {'result': False, 'message': "Account Not Activated"}
            return self.__beginAccountControl(newStatus = newStatus, operation = 'SETACCOUNTTRADESTATUS', cancelOrders = True)
        self.__announceAccountTradeStatus(newStatus)
        return {'result': True, 'message': None}

    def __announceAccountTradeStatus(self, newStatus):
        if self.__measurementPaperEnabled() and not newStatus:
            self.__measurementControl().armed = False
        if newStatus and not self.__tradeStatus and self.__measurementConfigured():
            self.__measurementControl().resume(time.time(), self.__positions)
        self.__tradeStatus = newStatus
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI',
                                prdAddress    = ('ACCOUNTS', self.__localID, 'tradeStatus'),
                                prdContent    = newStatus)
        self.__ipcA.sendFAR(targetProcess  = 'GUI',
                            functionID     = 'onAccountUpdate',
                            functionParams = {'updateType':     'UPDATED_TRADESTATUS',
                                              'updatedContent': self.__localID},
                            farrHandler    = None)

    def __beginAccountControl(self, newStatus, operation, cancelOrders):
        if not newStatus:
            self.__announceAccountTradeStatus(False)
        for position in self.__positions.values():
            position['_tradeHandlers'].clear()
        self.__accountControlRequest = {'operation': operation,
                                        'newStatus': newStatus,
                                        'stage': 'CANCELING' if cancelOrders else 'SETTLING',
                                        'requestID': None,
                                        'started_ns': time.monotonic_ns()}
        if cancelOrders:
            self.__tradeStatusClearRequired = True
            # Preserve create callbacks and fills until normal account updates settle them.
            for symbol, position in self.__positions.items():
                ocr = position['_orderCreationRequest']
                if ocr is None or ocr.get('createDispatchID') is not None:
                    continue
                ocr['createDispatchID'] = ocr['dispatchID']
                if ocr['results']:
                    previous = dict(ocr['results'][-1], localID = self.__localID, positionSymbol = symbol)
                    fill = self.__getMatchingOrderResult(functionResult = previous, ocr = ocr, allowCanceled = True, allowOpen = True)
                    ocr['fillResult'] = fill.copy() if fill is not None else None
            requestID = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI',
                                            functionID     = 'cancelATMOpenOrders',
                                            functionParams = {'localID': self.__localID},
                                            farrHandler    = self.__farr_onATMOpenOrdersCancellationResponse)
            if requestID is None:
                self.__accountControlRequest = None
                return {'result': False, 'message': "Cancellation Request Dispatch Failed"}
            self.__accountControlRequest['requestID'] = requestID
        return {'result': True, 'message': None, 'pending': True}

    def __completeAccountControl(self, result, message):
        control = self.__accountControlRequest
        self.__accountControlRequest = None
        if result:
            self.__tradeStatusClearRequired = False
            if control['operation'] == 'SETACCOUNTTRADESTATUS':
                self.__announceAccountTradeStatus(control['newStatus'])
        self.__accountControlResult = {'result': result, 'message': message}

    def processAccountControl(self):
        control = self.__accountControlRequest
        if control is None:
            return
        if _ACCOUNT_CONTROL_TIMEOUT_NS <= time.monotonic_ns()-control['started_ns']:
            if control['requestID'] is not None:
                self.__ipcA.cancelFAR(control['requestID'])
            self.__completeAccountControl(False, "Account Control Confirmation Timed Out")
            return
        if control['stage'] != 'SETTLING':
            return
        if any(position['_orderCreationRequest'] is not None or position.get('_uncertainOrder') is not None
               for position in self.__positions.values()):
            return
        if control['operation'] == 'SETACCOUNTTRADESTATUS':
            self.__completeAccountControl(True, None)
            return
        if any(position['_marginTypeControlRequest'] is not None or position['_leverageControlRequest'] is not None
               for position in self.__positions.values()):
            return
        self.__tradeStatusClearRequired = False
        control['stage'] = 'REMOVING'
        requestID = self.__ipcA.sendFAR(targetProcess  = 'BINANCEAPI',
                                        functionID     = 'removeAccountInstance',
                                        functionParams = {'localID': self.__localID},
                                        farrHandler    = self.__farr_onAccountInstanceRemovalResponse)
        if requestID is None:
            self.__completeAccountControl(False, "Account Instance Removal Request Dispatch Failed")
            return
        control['requestID'] = requestID

    def getAccountControlResult(self):
        result = self.__accountControlResult
        self.__accountControlResult = None
        return result

    def transferBalance(self, password, assetName, amount):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        #[2]: Account Type Check
        if self.__accountType != ACCOUNT_TYPE_VIRTUAL:
            return {'result':  False,
                    'message': "Not A Virtual Account"}

        #[3]: Balance Transfer
        vs = self.__virtualServer
        vs.transferBalance(localID   = self.__localID, 
                           assetName = assetName, 
                           amount    = amount)

        #[4]: Result Return
        return {'result':  True,
                'message': None}
    
    def updateAllocationRatio(self, password, assetName, newAllocationRatio):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}
        
        #[2]: Allocation Update & Announcement
        asset = self.__assets[assetName]
        if newAllocationRatio < 0: newAllocationRatio = 0
        if 1 < newAllocationRatio: newAllocationRatio = 1
        asset['allocationRatio'] = newAllocationRatio
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress    = ('ACCOUNTS', self.__localID, 'assets', assetName, 'allocationRatio'), 
                                prdContent    = newAllocationRatio)
        self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                            functionID     = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_ASSET', 'updatedContent': (self.__localID, assetName, 'allocationRatio')}, 
                            farrHandler    = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'assets', assetName, 'allocationRatio'), newAllocationRatio),]})

        #[3]: Result Return
        return {'result':  True,
                'message': None}
    
    def forceClearPosition(self, password, symbol, requestID):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        control = self.__accountControlRequest
        if (self.__accountType == ACCOUNT_TYPE_ACTUAL and control is not None
                and control['stage'] == 'REMOVING'):
            return {'result': False, 'message': "Ongoing Account Instance Removal"}

        #[2]: Trade Handlers Clearing
        position = self.__positions[symbol]
        position['_tradeHandlers'].clear()
        
        #[3]: OCR Check
        ocr = position['_orderCreationRequest']
        if ocr is not None:
            if ocr['status'] == 'RESTING':
                self.__orderCreationRequest_cancel(symbol = symbol)
                self.__logger(message = (f"OCR Canceling For {self.__localID}-{symbol} Before Termination In Response To Force Clear. Needs Force Clear Re-Attempt.\n"
                                         f" * OCR: {order_formatting.getFormattedOCRString(ocr = position['_orderCreationRequest'])}"),
                              logType = 'Update', 
                              color   = 'light_blue')
                return {'result':  False, 
                        'message': "Cancelling Resting Order, Retry Shortly"}
            return {'result':  False, 
                    'message': "OCR Not Empty"}
        
        #[4]: Quantity Check
        quantity = position['quantity']
        if quantity is None or quantity == 0.0:
            return {'result':  False, 
                    'message': "None/Zero-Quantity"}
        
        #[5]: Force Clearing
        #---[5-1]: Side & Quantity Determination
        if quantity < 0: 
            ocr_side     = 'BUY'
            ocr_quantity = -position['quantity']
        elif 0 < quantity: 
            ocr_side     = 'SELL'
            ocr_quantity = position['quantity']
        
        #---[5-2]: OCR Generation
        ocrGenResult = self.__orderCreationRequest_generate(symbol          = symbol, 
                                                            logicSource     = 'FORCECLEAR', 
                                                            orderType       = 'MARKET',
                                                            side            = ocr_side,
                                                            quantity        = ocr_quantity,
                                                            price           = None,
                                                            tcTrackerUpdate = None,
                                                            ipcRID          = requestID,
                                                            tradeHandlerID  = None)
        if ocrGenResult:
            self.__logger(message = (f"OCR Generated For {self.__localID}-{symbol} For Force Clear.\n"
                                     f" * OCR: {order_formatting.getFormattedOCRString(ocr = position['_orderCreationRequest'])}"),
                         logType = 'Update', 
                         color   = 'light_green')
        
        #[6]: Result Return
        if ocrGenResult:
            return {'result':  True, 
                    'message': None}
        else:
            return {'result':  False, 
                    'message': "OCR Generation Rejected"}
    
    def updatePositionTradeStatus(self, password, symbol, newTradeStatus):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}
        
        #[2]: New Trade Status Check
        position = self.__positions[symbol]
        if newTradeStatus and not position['tradable']:
            return {'result':  False,
                    'message': "Position Not Tradable"}
        
        #[3]: Trade Status Update & Announcement
        #---[3-1]: Trade Status
        position['tradeStatus'] = newTradeStatus
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress = ('ACCOUNTS', self.__localID, 'positions', symbol, 'tradeStatus'), 
                                prdContent = newTradeStatus)
        self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                            functionID     = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (self.__localID, symbol, 'tradeStatus')}, 
                            farrHandler    = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'positions', symbol, 'tradeStatus'), newTradeStatus)]})
        #---[3-2]: Abrupt Clearing Records Reset
        if newTradeStatus:
            acr = position['abruptClearingRecords']
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': [((self.__localID, 'positions', symbol, 'abruptClearingRecords'), acr.copy())]})
            
        #[4]: Linearized Analyses Request
        position['_linearizedAnalyses'] = None

        #[5]: Result Return
        return {'result':  True,
                'message': None}
    
    def updatePositionReduceOnly(self, password, symbol, newReduceOnly):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        #[2]: Reduce Only Update & Announcement
        position = self.__positions[symbol]
        position['reduceOnly'] = newReduceOnly
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress = ('ACCOUNTS', self.__localID, 'positions', symbol, 'reduceOnly'), 
                                prdContent = newReduceOnly)
        self.__ipcA.sendFAR(targetProcess = 'GUI', 
                            functionID = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (self.__localID, symbol, 'reduceOnly')}, 
                            farrHandler = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'positions', symbol, 'reduceOnly'), newReduceOnly)]})

        #[3]: Result Return
        return {'result':  True,
                'message': None}

    def updatePositionStopTradeOnFSL(self, password, symbol, newStopTradeOnFSL):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        #[2]: Stop Trade On FSL Update & Announcement
        position = self.__positions[symbol]
        position['stopTradeOnFSL'] = newStopTradeOnFSL
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress = ('ACCOUNTS', self.__localID, 'positions', symbol, 'stopTradeOnFSL'), 
                                prdContent = newStopTradeOnFSL)
        self.__ipcA.sendFAR(targetProcess = 'GUI', 
                            functionID = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (self.__localID, symbol, 'stopTradeOnFSL')}, 
                            farrHandler = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'positions', symbol, 'stopTradeOnFSL'), newStopTradeOnFSL)]})

        #[3]: Result Return
        return {'result':  True,
                'message': None}
    
    def updatePositionStopTradeOnUnknownTrade(self, password, symbol, newStopTradeOnUnknownTrade):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}

        #[2]: Stop Trade On Unknown Trade Update & Announcement
        position = self.__positions[symbol]
        position['stopTradeOnUnknownTrade'] = newStopTradeOnUnknownTrade
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress = ('ACCOUNTS', self.__localID, 'positions', symbol, 'stopTradeOnUnknownTrade'), 
                                prdContent = newStopTradeOnUnknownTrade)
        self.__ipcA.sendFAR(targetProcess = 'GUI', 
                            functionID = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (self.__localID, symbol, 'stopTradeOnUnknownTrade')}, 
                            farrHandler = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'positions', symbol, 'stopTradeOnUnknownTrade'), newStopTradeOnUnknownTrade)]})

        #[3]: Result Return
        return {'result':  True,
                'message': None}
    
    def updatePositionTraderParams(self, password, symbol, newCurrencyAnalysisCode, newTradeConfigurationCode, newAssumedRatio, newMaxAllocatedBalance):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': "Invalid Password"}
        
        #[2]: Instances
        lID       = self.__localID
        cas       = self.__currencyAnalyses
        tcs       = self.__tradeConfigurations
        positions = self.__positions
        position  = positions[symbol]
        assetName = position['quoteAsset']
        asset     = self.__assets[assetName]
        func_sendPRDEDIT = self.__ipcA.sendPRDEDIT
        func_sendFAR     = self.__ipcA.sendFAR

        #[3]: Quantity Check
        if position['quantity'] != 0:
            return {'result':  False, 
                    'message': "Non-Zero Quantity"}
        
        #[4]: Update
        position_prev = {dKey: position[dKey] for dKey in _GUIANNOUCEMENT_POSITIONDATANAMES}
        asset_prev    = {dKey: asset[dKey]    for dKey in _GUIANNOUCEMENT_ASSETDATANAMES}
        db_uReqs      = []
        changeCurrencyAnalysis = (position['currencyAnalysisCode'] != newCurrencyAnalysisCode and
                                  (newCurrencyAnalysisCode is None or cas.exists(code = newCurrencyAnalysisCode)))

        #---[4-1]: Trade Configuration Code
        if position['tradeConfigurationCode'] != newTradeConfigurationCode:
            if newTradeConfigurationCode is None or tcs.exists(code = newTradeConfigurationCode):
                self.__registerPositionTradeConfiguration(symbol = symbol, tradeConfigurationCode = newTradeConfigurationCode,
                                                          updateCurrencyAnalysis = not changeCurrencyAnalysis)
                clearSafety = position['tradeControlTracker'].get('clearSafety')
                position['tradeControlTracker'] = trade_control_tracker.getInitializedTradeControlTracker()
                if clearSafety is not None:
                    position['tradeControlTracker']['clearSafety'] = clearSafety
                db_uReqs.append(((lID, 'positions', symbol, 'tradeConfigurationCode'), position['tradeConfigurationCode']))
                db_uReqs.append(((lID, 'positions', symbol, 'tradeControlTracker'),    trade_control_tracker.copyTradeControlTracker(position['tradeControlTracker'])))

        #---[4-2]: Currency Analysis Code
        if changeCurrencyAnalysis:
            self.__registerPositionToCurrencyAnalysis(symbol = symbol, currencyAnalysisCode = newCurrencyAnalysisCode)
            db_uReqs.append(((lID, 'positions', symbol, 'currencyAnalysisCode'), position['currencyAnalysisCode']))

        #---[4-3]: Assumed Ratio
        if position['assumedRatio'] != newAssumedRatio:
            if isinstance(newAssumedRatio, (int, float)):
                if newAssumedRatio < 0: newAssumedRatio = 0
                if 1 < newAssumedRatio: newAssumedRatio = 1
                position['assumedRatio'] = newAssumedRatio
                db_uReqs.append(((lID, 'positions', symbol, 'assumedRatio'), newAssumedRatio))

        #---[4-4]: Max Allocated Balance
        if position['maxAllocatedBalance'] != newMaxAllocatedBalance:
            if isinstance(newMaxAllocatedBalance, (int, float)):
                newMaxAllocatedBalance = max(0, newMaxAllocatedBalance)
                position['maxAllocatedBalance'] = newMaxAllocatedBalance
                db_uReqs.append(((lID, 'positions', symbol, 'maxAllocatedBalance'), newMaxAllocatedBalance))

        #[5]: Tradability Check & MarginType and Leverage Update
        self.__checkPositionTradability(symbol           = symbol)
        self.__requestMarginTypeAndLeverageUpdate(symbol = symbol)
        tc = self.__tradeConfigurations_loaded.get(position['tradeConfigurationCode'], None)
        if tc is None: position['weightedAssumedRatio'] = None
        else:          position['weightedAssumedRatio'] = position['assumedRatio']*tc['leverage']
        asset['assumedRatio']         = sum(positions[s]['assumedRatio'] for s in asset['_positionSymbols'])
        asset['weightedAssumedRatio'] = sum(val for s in asset['_positionSymbols'] if (val := positions[s]['weightedAssumedRatio']) is not None)
        
        #[6]: DB Update Request
        if db_uReqs: 
            self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                             functionParams = {'updates': db_uReqs})

        #[7]: GUI Announcement
        for dKey, val_prev in position_prev.items():
            val_new = position[dKey]
            if val_prev == val_new:
                continue
            func_sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ACCOUNTS', lID, 'positions', symbol, dKey), prdContent = val_new)
            func_sendFAR(targetProcess = 'GUI', functionID = 'onAccountUpdate', functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (lID, symbol, dKey)}, farrHandler = None)
        for dKey, val_prev in asset_prev.items():
            val_new = asset[dKey]
            if val_prev == val_new:
                continue
            func_sendPRDEDIT(targetProcess = 'GUI', prdAddress = ('ACCOUNTS', lID, 'assets', assetName, dKey), prdContent = val_new)
            func_sendFAR(targetProcess = 'GUI', functionID = 'onAccountUpdate', functionParams = {'updateType': 'UPDATED_ASSET', 'updatedContent': (lID, assetName, dKey)}, farrHandler = None)
        
        #[8]: Result Return
        return {'result':  True,
                'message': None}
    
    def resetTradeControlTracker(self, password, symbol):
        #[1]: Password Check
        if not self.verifyPassword(password = password):
            return {'result':  False, 
                    'message': f"Invalid Password"}
        
        #[2]: Trade Control Reset (Run-Time Specific Parameters Are Not Reset)
        position = self.__positions[symbol]
        tcTracker_prev              = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])
        tcTracker_new               = trade_control_tracker.getInitializedTradeControlTracker()
        tcTracker_new['teff_model'] = tcTracker_prev['teff_model'].copy()
        tcTracker_new['strategyState'] = tcTracker_prev.get('strategyState', {})
        if 'clearSafety' in tcTracker_prev:
            tcTracker_new['clearSafety'] = tcTracker_prev['clearSafety']
        position['tradeControlTracker'] = tcTracker_new

        #[3]: Announcement
        tcTracker_copied = trade_control_tracker.copyTradeControlTracker(tradeControlTracker = position['tradeControlTracker'])
        self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                prdAddress = ('ACCOUNTS', self.__localID, 'positions', symbol, 'tradeControlTracker'), 
                                prdContent = tcTracker_copied)
        self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                            functionID     = 'onAccountUpdate', 
                            functionParams = {'updateType': 'UPDATED_POSITION', 'updatedContent': (self.__localID, symbol, 'tradeControlTracker')}, 
                            farrHandler    = None)
        self.__accountStorage.queueWrite(functionID     = 'editAccountData',
                                         functionParams = {'updates': [((self.__localID, 'positions', symbol, 'tradeControlTracker'), tcTracker_copied),]})
            
        #[4]: Result Return
        return {'result':  True,
                'message': None}
    #External Handlers END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



