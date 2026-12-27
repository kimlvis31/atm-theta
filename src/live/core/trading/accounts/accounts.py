#ATM Modules
from common.comm import ipc
import constants
from live.core import paper_timing
from common import diagnostics
from live.core.trading.accounts.account import Account
from live.core.cli.aaf import decryptAAF, safeActivationError

#Python Modules
import time
import termcolor
import bcrypt
import traceback
import re
from datetime import datetime

#Constants
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

KLINTERVAL   = constants.KLINTERVAL
KLINTERVAL_S = constants.KLINTERVAL_S

_VIRTUALACCOUNTS_UPDATE_INTERVAL_NS = 200e6
_AAF_ACTIVATION_TIMEOUT_S = 60.0
_AAF_CLEANUP_TIMEOUT_S = 30.0
_AAF_EXCHANGE_FAILURES = frozenset(('SERVERUNAVAILABLE', 'ORDERSTATUSPENDING', 'MAXACTIVATIONREACHED',
                                    'UIDMISMATCH', 'FUTURESDISABLED', 'UNEXPECTEDERROR', 'ACTIVATIONERROR'))

class Accounts:
    #Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, ipcA, tmConfig, currencies, currencies_lastKline, virtualServer, currencyAnalyses, tradeConfigurations, accountStorage):
        #[1]: System
        self.__ipcA                 = ipcA
        self.__tmConfig             = tmConfig
        self.__accountStorage       = accountStorage
        self.__currencies           = currencies
        self.__currencies_lastKline = currencies_lastKline
        self.__virtualServer        = virtualServer
        self.__currencyAnalyses     = currencyAnalyses
        self.__tradeConfigurations  = tradeConfigurations

        #[2]: Accounts
        self.__accounts                       = dict()
        self.__activating                     = dict()
        self.__aafActivating                  = dict()
        self.__descriptionsLoaded             = False
        self.__accountControlRequests         = dict()
        self.__virtualAccounts_lastUpdated_ns = 0
        
        #[3]: FAR Handlers
        ipcA.addFARHandler('addVirtualAccount', self.__far_addVirtualAccount, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)
        ipcA.addFARHandler('addAccount',                            self.__far_addAccount,                            executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('removeAccount',                         self.__far_removeAccount,                         executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)  #GUI
        ipcA.addFARHandler('activateAccount',                       self.__far_activateAccount,                       executionThread = _IPC_THREADTYPE_MT, immediateResponse = False) #GUI
        ipcA.addFARHandler('activateAccountAAF',                    self.__far_activateAccountAAF,                    executionThread = _IPC_THREADTYPE_MT, immediateResponse = False) #MAIN
        ipcA.addFARHandler('deactivateAccount',                     self.__far_deactivateAccount,                     executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)  #GUI
        ipcA.addFARHandler('setAccountTradeStatus',                 self.__far_setAccountTradeStatus,                 executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)  #GUI
        ipcA.addFARHandler('transferBalance',                       self.__far_transferBalance,                       executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('updateAllocationRatio',                 self.__far_updateAllocationRatio,                 executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('forceClearPosition',                    self.__far_forceClearPosition,                    executionThread = _IPC_THREADTYPE_MT, immediateResponse = False) #GUI
        ipcA.addFARHandler('updatePositionTradeStatus',             self.__far_updatePositionTradeStatus,             executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('updatePositionReduceOnly',              self.__far_updatePositionReduceOnly,              executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('updatePositionStopTradeOnFSL',          self.__far_updatePositionStopTradeOnFSL,          executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('updatePositionStopTradeOnUnknownTrade', self.__far_updatePositionStopTradeOnUnknownTrade, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('updatePositionTraderParams',            self.__far_updatePositionTraderParams,            executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('resetTradeControlTracker',              self.__far_resetTradeControlTracker,              executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('verifyPassword',                        self.__far_verifyPassword,                        executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #GUI
        ipcA.addFARHandler('onAccountDataReceival',                 self.__far_onAccountDataReceival,                 executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)  #BINANCEAPI
        
        #[4]: Request Account Data & Announce For Initial PRD Formatting
        ipcA.sendFAR(targetProcess  = 'TRADEMANAGER',
                     functionID     = 'loadAccountDescriptions',
                     functionParams = None, 
                     farrHandler    = self.__farr_onAccountDescriptionsLoadRequestResponse)
        ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'ACCOUNTS', prdContent = dict())
    #Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


    #IPC Handlers ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __farr_onAccountDescriptionsLoadRequestResponse(self, responder, requestID, functionResult):
        #[1]: Source Check
        if responder != 'TRADEMANAGER':
            return

        #[2]: Descriptions Read
        ads       = functionResult
        func_ac   = self.__addAccount
        allLoaded = True
        for lID, ad in ads.items():
            result = func_ac(localID            = lID,
                             buid               = ad['buid'],
                             accountType        = ad['accountType'],
                             password           = ad['hashedPassword'],
                             assets             = ad['assets'],
                             positions          = ad['positions'],
                             lastPeriodicReport = ad['lastPeriodicReport'],
                             isImport           = True)
            if result['result'] is not True:
                allLoaded = False
        self.__descriptionsLoaded = allLoaded
            
    def __far_onAccountDataReceival(self, requester, localID, accountData):
        #[1]: Source Check
        if requester != 'BINANCEAPI':
            return
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return
        
        #[3]: Account Update
        account.update(assets    = accountData['assets'], 
                       positions = accountData['positions'],
                       measurementCompletedAt = accountData.get('_measurementCompletedAt'),
                       measurementStartedAt = accountData.get('_measurementStartedAt'))

    def __far_addVirtualAccount(self, requester, requestID, localID, password):
        import re
        if requester != 'MAIN':
            return {'result': False}
        if not isinstance(localID, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', localID):
            return {'result': False}
        if not isinstance(password, str) or not 1 <= len(password.encode('utf-8')) <= 72:
            return {'result': False}
        result = self.__addAccount(localID = localID, buid = None, accountType = 'VIRTUAL',
                                   password = password, isImport = False)
        return {'result': result.get('result') is True, 'id': localID, 'virtual': True}

    def __far_addAccount(self, requester, requestID, localID, buid, accountType, password):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':    localID, 
                    'responseOn': 'ADDACCOUNT', 
                    'result':     False, 
                    'message':    'INVALIDREQUESTER'}

        #[2]: Account Add
        result = self.__addAccount(localID            = localID, 
                                   buid               = buid, 
                                   accountType        = accountType, 
                                   password           = password,
                                   assets             = None,
                                   positions          = None,
                                   lastPeriodicReport = None, 
                                   isImport           = False)
        
        #[3]: Result Handling
        if result['result']:
            return {'localID':    localID, 
                    'responseOn': 'ADDACCOUNT', 
                    'result':     True, 
                    'message':    f"Account '{localID}' Add Successful!"}
        else:
            return {'localID':    localID, 
                    'responseOn': 'ADDACCOUNT', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Add Failed! '{result['message']}'"}
    
    def __far_removeAccount(self, requester, requestID, localID, password):
        self.__requestAccountControl(requester, requestID, localID, password, 'REMOVEACCOUNT')

    def __far_verifyPassword(self, requester, requestID, localID, password):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':    localID, 
                    'responseOn': 'VERIFYPASSWORD', 
                    'result':     False, 
                    'message':    'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':    localID, 
                    'responseOn': 'VERIFYPASSWORD', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Password Verification Failed. 'Account Not Found'"}
        
        #[3]: Password Check
        isValid = account.verifyPassword(password = password)

        #[4]: Result Return
        return {'localID':         localID,
                'responseOn':      'VERIFYPASSWORD', 
                'result':          True, 
                'result_detailed': {'isPasswordCorrect': isValid},
                'message': None}
    
    def __far_activateAccount(self, requester, requestID, localID, password, encryption, apiKey, secretKey):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'localID':    localID, 
                                                   'responseOn': 'ACTIVATEACCOUNT', 
                                                   'result':     False, 
                                                   'message':    "INVALIDREQUESTER"},         
                                 requestID      = requestID, 
                                 complete       = True)
            return
        
        if localID in self.__aafActivating:
            self.__ipcA.sendFARR(targetProcess = requester,
                                 functionResult = {'localID': localID, 'responseOn': 'ACTIVATEACCOUNT',
                                                   'result': False, 'message': 'Ongoing Request'},
                                 requestID = requestID, complete = True)
            return

        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'localID':    localID, 
                                                   'responseOn': 'ACTIVATEACCOUNT', 
                                                   'result':     False, 
                                                   'message':    f"Account '{localID}' Activation Failed. 'Account Not Found'"},         
                                 requestID      = requestID, 
                                 complete       = True)
            return
        
        #[3]: Activation Attempt & Tracker Update
        result = account.activate(password   = password,
                                  encryption = encryption,
                                  apiKey     = apiKey,
                                  secretKey  = secretKey)
        
        #[4]: Result Handling
        if not result['result']:
            self.__ipcA.sendFARR(targetProcess  = 'GUI',
                                 functionResult = {'localID':    localID, 
                                                   'responseOn': 'ACTIVATEACCOUNT', 
                                                   'result':     False, 
                                                   'message':    f"Account '{localID}' Activation Failed. '{result['message']}'"},
                                 requestID      = requestID,
                                 complete       = True)
            return
        self.__activating[localID] = requestID

    def __far_activateAccountAAF(self, requester, requestID, localID, password, encryption, apiKey, secretKey, uid = None):
        if requester != 'MAIN':
            return
        try:
            validPassword = isinstance(password, str) and 1 <= len(password.encode('utf-8')) <= 72
        except UnicodeError:
            validPassword = False
        if (not isinstance(localID, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', localID) or
                not validPassword or
                (uid is not None and (type(uid) is not int or not 1 <= uid <= 2**63 - 1))):
            self.__sendAAFResult(requestID, False, 'INVALIDPARAMETERS')
            return
        if (not self.__descriptionsLoaded or localID in self.__aafActivating or
                localID in self.__activating or localID in self.__accountControlRequests):
            self.__sendAAFResult(requestID, False, 'ONGOINGREQUEST')
            return
        account = self.__accounts.get(localID)
        if account is None:
            if uid is None:
                self.__sendAAFResult(requestID, False, 'REGISTRATIONREQUIRED')
                return
            if self.__hasAAFUIDConflict(localID, uid):
                self.__sendAAFResult(requestID, False, 'DUPLICATEUID')
                return
        else:
            if uid is not None:
                self.__sendAAFResult(requestID, False, 'UIDNOTALLOWED')
                return
            description = account.getAccountDescription()
            if account.isVirtual() or description['accountType'] != 'ACTUAL':
                self.__sendAAFResult(requestID, False, 'VIRTUALACCOUNT')
                return
            if description['status'] == 'ACTIVE':
                self.__sendAAFResult(requestID, False, 'ALREADYACTIVE')
                return
            if description['status'] != 'INACTIVE' or description['tradeStatus'] is not False:
                self.__sendAAFResult(requestID, False, 'INVALIDSTATE')
                return
            uid = description['buid']
            if type(uid) is not int or not 1 <= uid <= 2**63 - 1:
                self.__sendAAFResult(requestID, False, 'INVALIDSTATE')
                return
            if self.__hasAAFUIDConflict(localID, uid):
                self.__sendAAFResult(requestID, False, 'DUPLICATEUID')
                return
        try:
            plainAPIKey, plainSecretKey = decryptAAF({'encryption': encryption, 'apiKey': apiKey, 'secretKey': secretKey}, password)
            if not plainAPIKey or not plainSecretKey:
                raise ValueError()
        except Exception:
            self.__sendAAFResult(requestID, False, 'DECRYPTIONFAILED')
            return
        pending = {'requestID': requestID, 'account': account, 'uid': uid, 'dispatchID': None,
                   'stage': 'ACTIVATING', 'deadline': time.monotonic() + _AAF_ACTIVATION_TIMEOUT_S}
        self.__aafActivating[localID] = pending
        try:
            if account is None:
                pending['hashedPassword'] = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
                pending['dispatchID'] = self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI',
                                                            functionID = 'generateAccountInstance',
                                                            functionParams = {'localID': localID, 'uid': uid,
                                                                              'apiKey': plainAPIKey, 'secretKey': plainSecretKey},
                                                            farrHandler = self.__farr_onAAFGenerationResponse)
            else:
                result = account.activate(password = password, encryption = None, apiKey = plainAPIKey, secretKey = plainSecretKey)
                if result['result'] is not True:
                    failure = 'INVALIDPASSWORD' if result.get('message') == 'Invalid Password' else 'ONGOINGREQUEST'
                    self.__finishAAF(localID, False, failure)
                    return
                pending['dispatchID'] = account.getActivationRequestID()
            if pending['dispatchID'] is None:
                self.__finishAAF(localID, False, 'REQUESTFAILED')
        except Exception:
            self.__finishAAF(localID, False, 'REQUESTFAILED')

    def __farr_onAAFGenerationResponse(self, responder, requestID, functionResult):
        if responder != 'BINANCEAPI':
            return
        for localID, pending in tuple(self.__aafActivating.items()):
            if pending['stage'] == 'ACTIVATING' and pending['account'] is None and pending['dispatchID'] == requestID:
                self.__handleAAFGenerationResult(localID, functionResult)
                return

    def __farr_onAAFCleanupResponse(self, responder, requestID, functionResult):
        if responder != 'BINANCEAPI':
            return
        for localID, pending in tuple(self.__aafActivating.items()):
            if pending['stage'] == 'CLEANING' and pending['dispatchID'] == requestID:
                if isinstance(functionResult, dict) and functionResult.get('result') is True:
                    self.__finishAAF(localID, False, pending['failure'])
                else:
                    pending['stage'] = 'BLOCKED'
                    self.__sendAAFResult(pending['requestID'], False, 'CLEANUPFAILED')
                return
    
    def __far_deactivateAccount(self, requester, requestID, localID, password):
        self.__requestAccountControl(requester, requestID, localID, password, 'DEACTIVATEACCOUNT')

    def __far_setAccountTradeStatus(self, requester, requestID, localID, password, newStatus):
        self.__requestAccountControl(requester, requestID, localID, password, 'SETACCOUNTTRADESTATUS', newStatus)

    def __far_transferBalance(self, requester, requestID, localID, password, asset, amount):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':    localID, 
                    'responseOn': 'BALANCETRANSFER', 
                    'result':     False, 
                    'message':    'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':    localID, 
                    'responseOn': 'BALANCETRANSFER', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Balance Transfer Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.transferBalance(password  = password, 
                                         assetName = asset, 
                                         amount    = amount)

        #[4]: Result Handling
        if result['result']:
            return {'localID':    localID, 
                    'responseOn': 'BALANCETRANSFER', 
                    'result':     True, 
                    'message':    f"Account '{localID}' Balance Transfer Successful!"}
        else:
            return {'localID':    localID, 
                    'responseOn': 'BALANCETRANSFER', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Balance Transfer Failed. '{result['message']}'"}
    
    def __far_updateAllocationRatio(self, requester, requestID, localID, password, asset, newAllocationRatio):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':    localID, 
                    'responseOn': 'ALLOCATIONRATIOUPDATE', 
                    'result':     False, 
                    'message':    'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':    localID, 
                    'responseOn': 'ALLOCATIONRATIOUPDATE', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Allocation Ratio Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updateAllocationRatio(password           = password, 
                                               assetName          = asset, 
                                               newAllocationRatio = newAllocationRatio)

        #[4]: Result Handling
        if result['result']:
            return {'localID':    localID, 
                    'responseOn': 'ALLOCATIONRATIOUPDATE', 
                    'result':     True, 
                    'message':    f"Account '{localID}' Allocation Ratio Update Successful!"}
        else:
            return {'localID':    localID, 
                    'responseOn': 'ALLOCATIONRATIOUPDATE', 
                    'result':     False, 
                    'message':    f"Account '{localID}' Allocation Ratio Update Failed. '{result['message']}'"}
    
    def __far_forceClearPosition(self, requester, requestID, localID, password, positionSymbol):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__ipcA.sendFARR(targetProcess  = requester, 
                                 functionResult = {'localID':        localID, 
                                                   'positionSymbol': positionSymbol, 
                                                   'responseOn':     'FORCECLEARPOSITION', 
                                                   'result':         False, 
                                                   'message':        "INVALIDREQUESTER"},         
                                 requestID      = requestID, 
                                 complete       = True)
            return
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            self.__ipcA.sendFARR(targetProcess  = "GUI", 
                                 functionResult = {'localID':        localID, 
                                                   'positionSymbol': positionSymbol, 
                                                   'responseOn':     'FORCECLEARPOSITION', 
                                                   'result':         False, 
                                                   'message':        f"Account '{localID}' Position '{positionSymbol}' Position Force Clear Failed. 'Account Not Found'"},         
                                 requestID      = requestID,
                                 complete       = True)
            return

        #[3]: Update
        result = account.forceClearPosition(password  = password, 
                                            symbol    = positionSymbol, 
                                            requestID = requestID)

        #[4]: Result Handling
        if not result['result']:
            self.__ipcA.sendFARR(targetProcess  = "GUI", 
                                 functionResult = {'localID':        localID, 
                                                   'positionSymbol': positionSymbol, 
                                                   'responseOn':     'FORCECLEARPOSITION', 
                                                   'result':         False, 
                                                   'message':        f"Account '{localID}' Position '{positionSymbol}' Position Force Clear Failed. '{result['message']}'"},         
                                 requestID      = requestID,
                                 complete       = True)
    
    def __far_updatePositionTradeStatus(self, requester, requestID, localID, password, positionSymbol, newTradeStatus):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADESTATUS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADESTATUS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Status Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updatePositionTradeStatus(password       = password, 
                                                   symbol         = positionSymbol, 
                                                   newTradeStatus = newTradeStatus)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADESTATUS', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Status Update Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADESTATUS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Status Update Failed. '{result['message']}'"}
    
    def __far_updatePositionReduceOnly(self, requester, requestID, localID, password, positionSymbol, newReduceOnly):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONREDUCEONLY', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONREDUCEONLY', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Reduce-Only Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updatePositionReduceOnly(password      = password, 
                                                  symbol        = positionSymbol, 
                                                  newReduceOnly = newReduceOnly)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONREDUCEONLY', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Reduce-Only Update Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONREDUCEONLY', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Reduce-Only Update Failed. '{result['message']}'"}

    def __far_updatePositionStopTradeOnFSL(self, requester, requestID, localID, password, positionSymbol, newStopTradeOnFSL):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONFSL', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONFSL', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-FSL Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updatePositionStopTradeOnFSL(password          = password, 
                                                      symbol            = positionSymbol, 
                                                      newStopTradeOnFSL = newStopTradeOnFSL)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONFSL', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-FSL Update Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONFSL', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-FSL Update Failed. '{result['message']}'"}

    def __far_updatePositionStopTradeOnUnknownTrade(self, requester, requestID, localID, password, positionSymbol, newStopTradeOnUnknownTrade):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONUNKNOWNTRADE', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONUNKNOWNTRADE', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-Unknown-Trade Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updatePositionStopTradeOnUnknownTrade(password                   = password, 
                                                               symbol                     = positionSymbol, 
                                                               newStopTradeOnUnknownTrade = newStopTradeOnUnknownTrade)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONUNKNOWNTRADE', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-Unknown-Trade Update Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONSTOPTRADEONUNKNOWNTRADE', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Stop-Trade-On-Unknown-Trade Update Failed. '{result['message']}'"}
    
    def __far_updatePositionTraderParams(self, requester, requestID, localID, password, positionSymbol, newCurrencyAnalysisCode, newTradeConfigurationCode, newAssumedRatio, newMaxAllocatedBalance):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADERPARAMS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADERPARAMS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trader Params Update Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.updatePositionTraderParams(password                  = password, 
                                                    symbol                    = positionSymbol, 
                                                    newCurrencyAnalysisCode   = newCurrencyAnalysisCode, 
                                                    newTradeConfigurationCode = newTradeConfigurationCode,
                                                    newAssumedRatio           = newAssumedRatio, 
                                                    newMaxAllocatedBalance    = newMaxAllocatedBalance)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADERPARAMS', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trader Params Update Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'UPDATEPOSITIONTRADERPARAMS', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trader Params Update Failed. '{result['message']}'"}
    
    def __far_resetTradeControlTracker(self, requester, requestID, localID, password, positionSymbol):
        #[1]: Source Check
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'localID':        localID, 
                    'responseOn':     'RESETTRADECONTROLTRACKER', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        'INVALIDREQUESTER'}
        
        #[2]: Account Check
        account = self.__accounts.get(localID, None)
        if account is None:
            return {'localID':        localID, 
                    'responseOn':     'RESETTRADECONTROLTRACKER', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Control Tracker Reset Failed. 'Account Not Found'"}

        #[3]: Update
        result = account.resetTradeControlTracker(password = password, 
                                                  symbol   = positionSymbol)

        #[4]: Result Handling
        if result['result']:
            return {'localID':        localID, 
                    'responseOn':     'RESETTRADECONTROLTRACKER', 
                    'positionSymbol': positionSymbol,
                    'result':         True, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Control Tracker Reset Successful!"}
        else:
            return {'localID':        localID, 
                    'responseOn':     'RESETTRADECONTROLTRACKER', 
                    'positionSymbol': positionSymbol,
                    'result':         False, 
                    'message':        f"Account '{localID}' Position '{positionSymbol}' Trade Control Tracker Reset Failed. '{result['message']}'"}
    #IPC Handlers END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------




    
    #Internal Handlers ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __sendAAFResult(self, requestID, result, failType, diagnostics = None):
        response = {'result': result, 'failType': failType}
        if not result and failType == 'ACTIVATIONERROR':
            response.update(safeActivationError(dict(diagnostics or {}, failType = failType)))
        self.__ipcA.sendFARR(targetProcess = 'MAIN', functionResult = response,
                             requestID = requestID, complete = True)

    def __finishAAF(self, localID, result, failType, diagnostics = None):
        pending = self.__aafActivating.pop(localID)
        self.__sendAAFResult(pending['requestID'], result, failType, diagnostics)

    def __hasAAFUIDConflict(self, localID, uid):
        return (any(otherID != localID and not account.isVirtual() and account.getAccountDescription()['buid'] == uid
                    for otherID, account in self.__accounts.items()) or
                any(otherID != localID and pending['uid'] == uid for otherID, pending in self.__aafActivating.items()))

    def __beginAAFCleanup(self, localID, failure):
        pending = self.__aafActivating[localID]
        pending.pop('hashedPassword', None)
        pending['failure'] = failure
        pending['stage'] = 'CLEANING'
        pending['deadline'] = time.monotonic() + _AAF_CLEANUP_TIMEOUT_S
        try:
            pending['dispatchID'] = self.__ipcA.sendFAR(targetProcess = 'BINANCEAPI',
                                                        functionID = 'removeAccountInstance',
                                                        functionParams = {'localID': localID},
                                                        farrHandler = self.__farr_onAAFCleanupResponse)
        except Exception:
            pending['dispatchID'] = None
        if pending['dispatchID'] is None:
            pending['stage'] = 'BLOCKED'
            self.__sendAAFResult(pending['requestID'], False, 'CLEANUPFAILED')

    def __handleAAFGenerationResult(self, localID, result):
        pending = self.__aafActivating[localID]
        if (not isinstance(result, dict) or type(result.get('result')) is not bool or
                (result['result'] is True and result.get('failType') is not None)):
            self.__beginAAFCleanup(localID, 'INVALIDRESPONSE')
            return
        if result['result'] is False:
            failure = result.get('failType')
            if failure == 'INVALIDRESPONSE':
                self.__beginAAFCleanup(localID, 'INVALIDRESPONSE')
                return
            self.__finishAAF(localID, False, failure if isinstance(failure, str) and failure in _AAF_EXCHANGE_FAILURES else 'ACTIVATIONFAILED',
                             safeActivationError(result))
            return
        account = pending['account']
        if account is None:
            if localID in self.__accounts or self.__hasAAFUIDConflict(localID, pending['uid']):
                self.__beginAAFCleanup(localID, 'REGISTRATIONFAILED')
                return
            try:
                added = self.__addAccount(localID = localID, buid = pending['uid'], accountType = 'ACTUAL',
                                          password = pending.pop('hashedPassword'), isImport = False, aafRegistration = True)
                if added['result'] is not True:
                    raise ValueError('Registration Failed')
                account = self.__accounts[localID]
                account.acceptVerifiedActivation()
            except Exception:
                self.__beginAAFCleanup(localID, 'REGISTRATIONFAILED')
                return
        self.__finishAAF(localID, True, None)

    def __processAAFActivations(self):
        if not self.__aafActivating:
            return
        now = time.monotonic()
        for localID, pending in tuple(self.__aafActivating.items()):
            if pending['stage'] == 'BLOCKED':
                continue
            if pending['stage'] == 'ACTIVATING' and pending['account'] is not None:
                result = pending['account'].getActivationResult()
                if result is not None:
                    self.__handleAAFGenerationResult(localID, result)
                    continue
            if now < pending['deadline']:
                continue
            dispatchID = pending['dispatchID']
            if dispatchID is not None:
                self.__ipcA.cancelFAR(dispatchID)
            if pending['stage'] == 'ACTIVATING':
                if pending['account'] is not None:
                    pending['account'].cancelActivationRequest()
                self.__beginAAFCleanup(localID, 'TIMEOUT')
            else:
                pending['stage'] = 'BLOCKED'
                self.__sendAAFResult(pending['requestID'], False, 'CLEANUPFAILED')

    def __requestAccountControl(self, requester, requestID, localID, password, operation, newStatus = None):
        if not self.__ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            self.__sendAccountControlResult(requester, requestID, localID, operation,
                                             {'result': False, 'message': 'INVALIDREQUESTER'})
            return
        if localID in self.__aafActivating:
            self.__sendAccountControlResult(requester, requestID, localID, operation,
                                             {'result': False, 'message': 'Ongoing Request'})
            return
        account = self.__accounts.get(localID)
        if account is None:
            self.__sendAccountControlResult(requester, requestID, localID, operation,
                                             {'result': False, 'message': 'Account Not Found'})
            return
        if localID in self.__accountControlRequests:
            if operation == 'SETACCOUNTTRADESTATUS' and newStatus is False:
                result = account.setAccountTradeStatus(password = password, newStatus = newStatus)
                if result.get('superseded'):
                    oldRequester, oldRequestID, oldOperation = self.__accountControlRequests[localID]
                    self.__sendAccountControlResult(oldRequester, oldRequestID, localID, oldOperation,
                                                     {'result': False, 'message': 'Trade ON Request Superseded By OFF'})
                    self.__accountControlRequests[localID] = (requester, requestID, operation)
                    return
            else:
                result = {'result': False, 'message': 'Ongoing Account Control Request'}
            self.__sendAccountControlResult(requester, requestID, localID, operation, result)
            return
        if operation == 'REMOVEACCOUNT':
            result = account.remove(password = password)
        elif operation == 'DEACTIVATEACCOUNT':
            result = account.deactivate(password = password)
        else:
            result = account.setAccountTradeStatus(password = password, newStatus = newStatus)
        if result.get('pending'):
            self.__accountControlRequests[localID] = (requester, requestID, operation)
            return
        if result['result'] and operation == 'REMOVEACCOUNT':
            self.__removeAccountInstance(localID, account)
        self.__sendAccountControlResult(requester, requestID, localID, operation, result)

    def __removeAccountInstance(self, localID, account):
        del self.__accounts[localID]
        if account.isVirtual():
            self.__virtualServer.removeAccount(localID = localID)
        self.__ipcA.sendPRDREMOVE(targetProcess = 'GUI', prdAddress = ('ACCOUNTS', localID))
        self.__ipcA.sendFAR(targetProcess  = 'GUI',
                            functionID     = 'onAccountUpdate',
                            functionParams = {'updateType': 'REMOVED', 'updatedContent': localID},
                            farrHandler    = None)

    def __sendAccountControlResult(self, requester, requestID, localID, operation, result):
        action = {'REMOVEACCOUNT': 'Removal',
                  'DEACTIVATEACCOUNT': 'Deactivation',
                  'SETACCOUNTTRADESTATUS': 'Trade Status Update'}[operation]
        message = f"Account '{localID}' {action} Successful!" if result['result'] else f"Account '{localID}' {action} Failed. '{result['message']}'"
        self.__ipcA.sendFARR(targetProcess  = requester,
                             functionResult = {'localID': localID,
                                               'responseOn': operation,
                                               'result': result['result'],
                                               'message': message},
                             requestID      = requestID,
                             complete       = True)

    def __addAccount(self, localID, buid, accountType, password, assets = None, positions = None, lastPeriodicReport = None, isImport = True, aafRegistration = False):
        #[1]: ID Check
        try:
            pendingUID = int(buid) if accountType == 'ACTUAL' else None
        except (TypeError, ValueError, OverflowError):
            pendingUID = None
        if (localID is None or localID in self.__accounts or
                (not aafRegistration and (localID in self.__aafActivating or
                 (pendingUID is not None and any(pending['uid'] == pendingUID for pending in self.__aafActivating.values()))))):
            self.__logger(message = f"Account '{localID}' Add Failed. 'Check Account Name'",
                          logType = 'Warning', 
                          color   = 'light_red')
            return {'result':  False, 
                    'message': "Check Account Name"}

        #[2]: Account Generation
        try:
            #[2-1]: Instance Generation
            account = Account(accountStorage       = self.__accountStorage,
                              ipcA                 = self.__ipcA,
                              tmConfig             = self.__tmConfig, 
                              currencies           = self.__currencies, 
                              currencies_lastKline = self.__currencies_lastKline, 
                              virtualServer        = self.__virtualServer,
                              currencyAnalyses     = self.__currencyAnalyses,
                              tradeConfigurations  = self.__tradeConfigurations,
                              localID              = localID,
                              accountType          = accountType,
                              buid                 = buid,
                              hashedPassword       = password if isImport or aafRegistration else bcrypt.hashpw(password=password.encode(encoding = "utf-8"), salt=bcrypt.gensalt()),
                              assets               = assets,
                              positions            = positions,
                              lastPeriodicReport   = lastPeriodicReport)
            self.__accounts[localID] = account
            
            #[2-2]: Virtual Account Registration
            if account.isVirtual():
                self.__virtualServer.addAccount(localID   = localID,
                                                assets    = assets,
                                                positions = positions)

            #[2-3]: If This Is A New Account, Dispatch Account Description Save Request & Announce Via PRD and FAR
            accountDescription = account.getAccountDescription()
            self.__ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                                    prdAddress    = ('ACCOUNTS', localID), 
                                    prdContent    = accountDescription)
            if not isImport: 
                self.__ipcA.sendFAR(targetProcess  = 'GUI', 
                                    functionID     = 'onAccountUpdate', 
                                    functionParams = {'updateType': 'ADDED', 'updatedContent': localID}, 
                                    farrHandler    = None)

        #[3]: Exception Handling
        except Exception as e: 
            self.__logger(message = (f"An Account Add Failed Due To An Unexpected Error.\n"
                                     f" * Local ID:       {localID}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"), 
                          logType = 'Error',
                          color   = 'light_red')
            return {'result':  False, 
                    'message': f"{str(e)}"}
        
        #[4]: Result Return
        return {'result':  True,  
                'message': None}
    
    def __logger(self, message, logType, color):
        if not self.__tmConfig[f'print_{logType}']:
            return
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        msg      = f"[TRADEMANAGER-ACCOUNTSWORKER-{time_str}] {message}"
        print(termcolor.colored(msg, color))
    #Internal Handlers END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #External Handlers ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def getDiagnosticStatus(self, code = None, symbols = None, periodic = False):
        if (code is not None and type(code) is not str or
                symbols is not None and (not isinstance(symbols, (tuple, list)) or len(symbols) > 50 or
                                          any(type(symbol) is not str for symbol in symbols))):
            return {'result': False, 'message': 'INVALID_DIAGNOSTIC_FILTER'}
        rows = []
        for localID, account in self.__accounts.items():
            if code is not None and code != localID:
                continue
            row = account.getDiagnosticStatus(symbols=symbols, periodic=periodic)
            positions = tuple(row['positions'].items())
            chunks = max(1, (len(positions)+49)//50)
            for batch in range(chunks):
                rows.append(dict(row, positions=dict(positions[batch*50:(batch+1)*50]),
                                 symbolBatch=batch, symbolBatches=chunks))
        return {'result': True, 'accounts': rows}

    def getPaperTestStatus(self, code = None, symbols = None, allowMixedReadOnly = False):
        """Read only, bounded diagnostics for the three isolated paper test accounts."""
        from copy import deepcopy
        allowed = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
        rejected = {'result': False, 'message': 'PAPER_ACCOUNT_GUARD_REJECTED'}
        if type(allowMixedReadOnly) is not bool:
            return rejected
        if code is not None and code not in allowed:
            return rejected
        if symbols is None:
            symbols = ()
        if (not isinstance(symbols, (tuple, list)) or len(symbols) > 50 or
            any(type(symbol) is not str or not symbol.endswith('USDT') for symbol in symbols) or
            len(set(symbols)) != len(symbols)):
            return rejected
        if allowMixedReadOnly:
            # Classify unrelated accounts without reading real descriptions/UIDs.
            for localID, account in self.__accounts.items():
                if localID == 'ATM_PAPER_04':
                    if not account.isVirtual() or self.__virtualServer.getAccount(localID) is None:
                        return rejected
                    fourth = account.getAccountDescription()
                    if fourth.get('accountType') != 'VIRTUAL' or fourth.get('buid') is not None:
                        return rejected
                elif localID in allowed:
                    if not account.isVirtual() or self.__virtualServer.getAccount(localID) is None:
                        return rejected
                elif (not isinstance(localID, str) or localID.casefold() in {name.casefold() for name in allowed}
                      or account.isVirtual()):
                    return rejected
            if any(localID not in self.__accounts for localID in allowed):
                return rejected
        elif any(localID not in allowed or not account.isVirtual()
                 for localID, account in self.__accounts.items()):
            return rejected
        items = []
        for localID in allowed:
            account = self.__accounts.get(localID)
            if account is None or (code is not None and code != localID):
                continue
            description = account.getAccountDescription()
            if description['accountType'] != 'VIRTUAL' or description['buid'] is not None:
                return rejected
            positions = {}
            for symbol in symbols:
                position = description['positions'].get(symbol)
                if position is None:
                    continue
                positions[symbol] = {key: deepcopy(position.get(key)) for key in
                                     ('tradeStatus', 'tradable', 'currencyAnalysisCode', 'tradeConfigurationCode',
                                      'quantity', 'entryPrice', 'currentPrice', 'leverage', 'isolated',
                                      'assumedRatio', 'maxAllocatedBalance', 'allocatedBalance', 'unrealizedPNL',
                                      'openOrderInitialMargin')}
                tracker = position.get('tradeControlTracker', {})
                positions[symbol]['decisionState'] = deepcopy({key: tracker.get(key) for key in
                                                              ('teff_model', 'strategyState', 'strategyObservations')})
                positions[symbol]['strategyEvaluation'] = account.getPaperStrategyEvaluation(symbol)
                positions[symbol]['orderRequestPending'] = position.get('_orderCreationRequest') is not None
                positions[symbol]['pendingHandlers'] = len(position.get('_tradeHandlers', ()))
            asset = description['assets'].get('USDT', {})
            items.append({'id': localID, 'virtual': True, 'status': description['status'],
                          'tradeStatus': description['tradeStatus'],
                          'virtualServerConfirmed': self.__virtualServer.getAccount(localID) is not None,
                          'enabledOutsideSelection': sum(position['tradeStatus'] is True
                                                         for symbol, position in description['positions'].items()
                                                         if symbol not in symbols) if symbols else 0,
                          'assets': {'USDT': {key: asset.get(key) for key in
                                             ('crossWalletBalance', 'walletBalance', 'availableBalance',
                                              'allocationRatio', 'unrealizedPNL')}},
                          'positions': positions})
        configurations = {name: self.__tradeConfigurations.getConfiguration(name)
                          for name in ('PAPER_T01', 'PAPER_T02', 'PAPER_T03')}
        return {'result': True, 'items': items, 'tradeConfigurations': configurations}

    def getMeasurementPaperStatus(self):
        """Only the fixed fourth virtual account; never inspect real accounts."""
        import secrets
        from copy import deepcopy
        rejected = {'result': False, 'message': 'MEASUREMENT_PAPER_GUARD_REJECTED'}
        if any(type(name) is not str or (name != 'ATM_PAPER_04' and name.casefold() == 'atm_paper_04')
               for name in self.__accounts):
            return rejected
        account = self.__accounts.get('ATM_PAPER_04')
        if account is None:
            return {'result': True, 'exists': False, 'id': 'ATM_PAPER_04'}
        if not account.isVirtual() or self.__virtualServer.getAccount('ATM_PAPER_04') is None:
            return rejected
        description = account.getAccountDescription()
        if description.get('accountType') != 'VIRTUAL' or description.get('buid') is not None:
            return rejected
        # A runtime observation epoch proves object equality, not historical
        # account creation. The runner separately records acknowledged creation.
        identity = getattr(self, '_Accounts__measurementPaperIdentity', None)
        if identity is None or identity[0] is not account:
            identity = (account, secrets.token_hex(16), time.time())
            self.__measurementPaperIdentity = identity
        selected = ('XRPUSDT', 'RKLBUSDT')
        rows = {}
        for symbol in selected:
            position = description['positions'].get(symbol)
            if position is None:
                continue
            rows[symbol] = {key: deepcopy(position.get(key)) for key in (
                'tradeStatus', 'tradable', 'currencyAnalysisCode', 'tradeConfigurationCode',
                'quantity', 'entryPrice', 'currentPrice', 'leverage', 'isolated',
                'assumedRatio', 'maxAllocatedBalance', 'allocatedBalance', 'unrealizedPNL')}
            rows[symbol]['orderRequestPending'] = position.get('_orderCreationRequest') is not None
            rows[symbol]['pendingHandlers'] = len(position.get('_tradeHandlers', ()))
        asset = description['assets'].get('USDT', {})
        return {'result': True, 'exists': True, 'id': 'ATM_PAPER_04',
                'virtual': True, 'uidAbsent': True, 'virtualServerConfirmed': True,
                'runtimeToken': identity[1], 'runtimeObservedAt': identity[2],
                'status': description['status'], 'tradeStatus': description['tradeStatus'],
                'enabledOutsideSelection': sum(p.get('tradeStatus') is True
                    for symbol, p in description['positions'].items() if symbol not in selected),
                'nonzeroOutsideSelection': sum(p.get('quantity') is not None and p.get('quantity') != 0
                    for symbol, p in description['positions'].items() if symbol not in selected),
                'unknownOutsideSelection': sum(p.get('quantity') is None
                    for symbol, p in description['positions'].items() if symbol not in selected),
                'pendingOutsideSelection': sum(p.get('_orderCreationRequest') is not None or bool(p.get('_tradeHandlers'))
                    for symbol, p in description['positions'].items() if symbol not in selected),
                'assets': {'USDT': {key: asset.get(key) for key in (
                    'crossWalletBalance', 'walletBalance', 'marginBalance', 'allocationRatio', 'availableBalance')}},
                'positions': rows, 'measurement': account.getTwoSymbolMeasurementStatus()}

    def getStatus(self, code = None):
        items = []
        for localID, account in self.__accounts.items():
            if code is not None and localID != code:
                continue
            description = account.getAccountDescription()
            items.append({'id': localID,
                          'virtual': account.isVirtual(),
                          'status': description['status'],
                          'tradeStatus': description['tradeStatus']})
        return items

    def process(self):
        self.__processAAFActivations()
        #[1]: Instances
        vs         = self.__virtualServer
        accounts   = self.__accounts
        activating = self.__activating
        func_sendFARR = self.__ipcA.sendFARR

        #[2]: Actual Accounts Activation Check
        cleared = []
        for lID, requestID in activating.items():
            #[2-1]: Result Check
            aResult = accounts[lID].getActivationResult()
            if aResult is None:
                continue
            #[2-2]: Response Dispatch
            result = aResult['result']
            msg    = aResult['message']
            if result: msg = f"Account '{lID}' Activation Successful!"
            else:      msg = f"Account '{lID}' Activation Failed. '{msg}'"
            func_sendFARR(targetProcess  = 'GUI', 
                          functionResult = {'localID':    lID, 
                                            'responseOn': 'ACTIVATEACCOUNT', 
                                            'result':     result, 
                                            'message':    msg}, 
                          requestID      = requestID, 
                          complete       = True)
            #[2-3]: Cleared IDs Collection
            cleared.append(lID)
        #---[2-4]: Tracker Update
        for lID in cleared:
            del self.__activating[lID]

        # Actual account control completes after cancellation, fill settlement and disconnection confirmation.
        for lID, (requester, requestID, operation) in tuple(self.__accountControlRequests.items()):
            account = accounts[lID]
            account.processAccountControl()
            result = account.getAccountControlResult()
            if result is None:
                continue
            if result['result'] and operation == 'REMOVEACCOUNT':
                self.__removeAccountInstance(lID, account)
            del self.__accountControlRequests[lID]
            self.__sendAccountControlResult(requester, requestID, lID, operation, result)

        #[3]: Virtual Accounts Update
        t_current_ns = time.perf_counter_ns()
        if _VIRTUALACCOUNTS_UPDATE_INTERVAL_NS <= t_current_ns-self.__virtualAccounts_lastUpdated_ns:
            timingPrevious = []
            timingDeadline_ns = self.__virtualAccounts_lastUpdated_ns + int(_VIRTUALACCOUNTS_UPDATE_INTERVAL_NS)
            #[3-1]: Position Control Request Responses
            for fr, rID in vs.getPositionControlRequestResponses():
                account = accounts.get(fr['localID'], None)
                if account is None:
                    continue
                account.onPositionControlRequestsResponse(functionResult = fr, requestID = rID)

            #[3-2]: Accounts Update
            for lID, account in accounts.items():
                #[3-2-1]: Type Check
                if not account.isVirtual():
                    continue

                #[3-2-2]: Virtual Server Account
                account_vs = vs.getAccount(localID = lID)

                #[3-2-3]: Account Data Update
                timingSnapshot_ns = time.perf_counter_ns()
                timingEnabled = (diagnostics.enabled() or lID in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03') and
                                 self.__tmConfig.get('print_Warning', False))
                if timingEnabled:
                    paper_timing.begin(lID, timingDeadline_ns, t_current_ns, timingSnapshot_ns, timingPrevious,
                                       legacy=lID in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03') and self.__tmConfig.get('print_Warning', False))
                try:
                    account.update(assets    = account_vs.getAssets(),
                                   positions = account_vs.getPositions())
                finally:
                    timingElapsed_ns = time.perf_counter_ns() - timingSnapshot_ns
                    timingPrevious.append((lID, timingElapsed_ns))
                    if timingEnabled:
                        timingMessage = paper_timing.end(lID)
                        if timingMessage is not None:
                            try:
                                self.__logger(message = timingMessage, logType = 'Update', color = 'light_blue')
                            except Exception:
                                # Diagnostic output must not interrupt account updates.
                                pass
                
            #[3-3]: Timer Update
            self.__virtualAccounts_lastUpdated_ns = t_current_ns
    
    def onNewCurrency(self, symbol):
        #[1]: Accounts Response
        for account in self.__accounts.values():
            account.onNewCurrency(symbol = symbol)

    def onKlineStreamReceival(self, symbol, kline):
        #[1]: Accounts Response
        for account in self.__accounts.values():
            account.onKlineStreamReceival(symbol = symbol, kline = kline)
                
    def onTradeConfigurationAdd(self, tradeConfigurationCode):
        #[1]: Accounts Response
        for account in self.__accounts.values():
            account.onTradeConfigurationAdd(tradeConfigurationCode = tradeConfigurationCode)

    def onCurrencyAnalysisAdd(self, currencyAnalysisCode):
        #[1]: Accounts Response
        for account in self.__accounts.values():
            account.onCurrencyAnalysisAdd(currencyAnalysisCode = currencyAnalysisCode)
    #External Handlers END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
