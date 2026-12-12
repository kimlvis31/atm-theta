import threading
import termcolor
import time
import traceback
import queue
import pickle
import uuid
from collections import deque
from datetime import datetime, timezone, tzinfo

_MESSAGETYPE_PRDEDIT   = 0
_MESSAGETYPE_PRDREMOVE = 1
_MESSAGETYPE_FAR       = 2
_MESSAGETYPE_FARR      = 3
_MESSAGETYPE_FORWARD   = 4

_THREADTYPE_MT = 0
_THREADTYPE_AT = 1
_THREADTYPES = (_THREADTYPE_MT, _THREADTYPE_AT)

_RID_INITIALAVAILABLES = 1000

_PRD_INVALIDADDRESS    = '#INVALIDADDRESS#'
_FAR_INVALIDFUNCTIONID = '#INVALIDFUNCTIONID#'
_FAR_DELIVERYFAILED    = '#DELIVERYFAILED#'
_FAR_TIMEOUT           = '#TIMEOUT#'

class IPCAssistant:
    #Initialization ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, processName, queues, programID = None, socketConfig = None):
        self.processName = processName
        self.__queues    = queues
        self.programID   = programID
        self.__settings  = None
        self.__bridge    = None
        if socketConfig is not None and socketConfig.get('enabled', False):
            from common.ipc_socket import SocketSettings
            self.__settings = SocketSettings(programID, socketConfig)
            self.programID = self.__settings.programID
        
        #Dictionary Formatting of Internal Fast-Call Functions
        self.__messageInterpreters = {_MESSAGETYPE_PRDEDIT:   self.__messageInterpreter_PRDEDIT,
                                      _MESSAGETYPE_PRDREMOVE: self.__messageInterpreter_PRDREMOVE,
                                      _MESSAGETYPE_FAR:       self.__messageInterpreter_FAR,
                                      _MESSAGETYPE_FARR:      self.__messageInterpreter_FARR}

        #Message Control
        self.__PRD = dict()
        for otherProcessName in [processName for processName in self.__queues if processName != self.processName]: 
            self.__PRD[otherProcessName] = dict()
        self.__FARs_MT      = deque()
        self.__FARRs_MT     = deque()
        self.__FARHandlers  = dict()
        self.__FARRHandlers = dict()
        self.__requestLock = threading.RLock()
        self.__remoteRequests = dict()

        #RID Control
        self.requestIDs_Availables = set(range(0, _RID_INITIALAVAILABLES))
        self.requestIDs_nPrepared  = len(self.requestIDs_Availables)

        #Assistant Thread
        self.__continueLoop = True
        if self.processName == 'MAIN' and self.__settings is not None:
            from common.ipc_socket import SocketBridge
            self.__bridge = SocketBridge(self.__settings, self.__receiveRemote, self.__deliveryFailed,
                                         lambda message: self.__logger(message, 'light_red'))
            self.__messageInterpreters[_MESSAGETYPE_FORWARD] = self.__forwardRemote
        self.__thread_MessageReceiver = threading.Thread(target = self.__receiveMessages, args = (), daemon = False)
        try:
            self.__thread_MessageReceiver.start()
        except BaseException:
            if self.__bridge is not None:
                self.__bridge.close()
            raise
    #Initialization END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Termination ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def terminate(self):
        with self.__requestLock:
            self.__continueLoop = False
        if self.__bridge is not None:
            self.__bridge.close()
        if self.__thread_MessageReceiver is not threading.current_thread():
            self.__thread_MessageReceiver.join()
    #Termination END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #System -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __logger(self, message, color):
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        print(termcolor.colored(f"[IPC@{self.processName}-{time_str}] {message}", color))
    #System END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Process ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __receiveMessages(self):
        #[1]: Instances
        myQueue = self.__queues[self.processName]
        mis     = self.__messageInterpreters
        logger  = self.__logger
        nextExpiry = 0.0
        #[2]: Message Receiver Thread Loop
        while self.__continueLoop:
            #[2-1]: Expected Handling
            try: 
                if self.__settings is not None and time.monotonic() >= nextExpiry:
                    self.__expireRequests()
                    nextExpiry = time.monotonic() + 0.1
                processFrom, messageType, messageContent = myQueue.get(timeout = 0.1 if self.__settings is not None else 1)
                mis[messageType](processFrom, messageContent)
            #[2-2]: On Queue Empty - Simply Ignore (When Queue Timeout Occurs While Being Empty)
            except queue.Empty:
                continue
            #[2-3]: Unexpected Exception (Exception During Loop Discontinuation Can Be Ignored)
            except Exception as e: 
                if self.__continueLoop:
                    logger(message = (f"An Unexpected Error Occurred While Attempting To Receive Message From The Queue\n"
                                      f" * Error:          {e}\n"
                                      f" * Detailed Trace: {traceback.format_exc()}"),
                           color   = 'light_red')

        # Close outstanding remote requests on the assistant thread. MT callbacks stay
        # available to processFARRs even if the caller terminates before draining them.
        with self.__requestLock:
            pending = tuple(self.__remoteRequests.items())
        for requestID, (target, _) in pending:
            self.__messageInterpreter_FARR(target, (_FAR_DELIVERYFAILED, requestID, True))
        with self.__requestLock:
            for requestID in self.__FARRHandlers:
                self.__retrieveRequestID(requestID)
            self.__FARRHandlers.clear()
        self.__FARs_MT.clear()

    #---PRDEDIT
    def __messageInterpreter_PRDEDIT(self, processName, content):
        try:
            prdAddress = content[0]
            prdContent = content[1]
            #[1]: Root Target
            remote = '/' in processName
            target = self.__PRD.setdefault(processName, {}) if remote else self.__PRD[processName]
            #[2]: Tuple Or List Address
            if isinstance(prdAddress, (tuple, list)):
                for key in prdAddress[:-1]:
                    target = target.setdefault(key, {}) if remote and isinstance(target, dict) else target[key]
                target[prdAddress[-1]] = prdContent
            #[3]: Singular Address
            else:
                target[prdAddress] = prdContent
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Handle PRD Edit Message\n"
                                     f" * Target Process: {processName}\n"
                                     f" * Content:        {content}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          color   = 'light_red')

    #---PRDREMOVE
    def __messageInterpreter_PRDREMOVE(self, processName, content):
        try:
            prdAddress = content[0]
            #[1]: Root Target
            target = self.__PRD[processName]
            #[2]: Tuple Or List Address
            if isinstance(prdAddress, (tuple, list)):
                for key in prdAddress[:-1]:
                    target = target[key]
                del target[prdAddress[-1]]
            #[3]: Singular Address
            else:
                del target[prdAddress]
        except Exception as e: 
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Handle PRD Removal Message\n"
                                     f" * Target Process: {processName}\n"
                                     f" * Content:        {content}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          color   = 'light_red')

    #---FAR
    def __messageInterpreter_FAR(self, processName, content):
        #[1]: Identity
        requester = processName
        functionID, functionParams, requestID = content

        #[2]: Function ID Check
        farHandler = self.__FARHandlers.get(functionID, None)
        if farHandler is None:
            if requestID is not None: self.sendFARR(requester, _FAR_INVALIDFUNCTIONID, requestID)
            self.__logger(message = (f"A FAR For An Unregistered Function ID Detected\n"
                                     f" * Requester:       {requester}\n"
                                     f" * Function ID:     {functionID}\n"
                                     f" * Function Params: {functionParams}\n"
                                     f" * Request ID:      {requestID}"),
                          color   = 'light_red')
            return
            
        #[3]: FAR Handling
        hFunc, eThread, immedResponse = farHandler
        if hFunc is None: return
        #---[3-1]: Handle On Main Thread - Add To Queue
        if eThread == _THREADTYPE_MT: 
            self.__FARs_MT.append((processName, functionID, functionParams, requestID))

        #---[3-2]: Handle On Assistant Thread - Handle Now
        elif eThread == _THREADTYPE_AT:
            try:
                #[2-1-3]: Parameters
                args = [requester,]
                if requestID is not None:
                    args.append(requestID)
                kwargs = functionParams if isinstance(functionParams, dict) else {}

                #[2-1-4]: Function Execution
                functionResult = hFunc(*args, **kwargs)

                #[2-1-5]: Dispatch Result (If Response Is Needed Immediately And Response Is Expected)
                if immedResponse and requestID is not None:
                    self.sendFARR(requester, functionResult, requestID)
            except Exception as e:
                self.__logger(message = (f"An Unexpected Error Occurred While Processing A FAR on Assistant Thread\n"
                                        f" * Error:          {e}\n"
                                        f" * Detailed Trace: {traceback.format_exc()}"),
                              color   = 'light_red')

    #---FARR
    def __messageInterpreter_FARR(self, processName, content, expiryOnly = False):
        functionResult, requestID, complete = content
        with self.__requestLock:
            handler = self.__FARRHandlers.get(requestID)
            if handler is None:
                return
            remote = self.__remoteRequests.get(requestID)
            if remote is not None:
                if remote[0] != processName:
                    return
                now = time.monotonic()
                if expiryOnly and now < remote[1]:
                    return
                if now >= remote[1]:
                    functionResult, complete = _FAR_TIMEOUT, True
                elif not complete:
                    self.__remoteRequests[requestID] = (processName, now + self.__settings.requestTimeout_s)
            elif '/' in processName:
                return
            if complete:
                del self.__FARRHandlers[requestID]
                self.__remoteRequests.pop(requestID, None)
            hFunc, eThread = handler
            invocation = (hFunc, processName, requestID, functionResult, complete and remote is None)
            if eThread == _THREADTYPE_MT:
                self.__FARRs_MT.append(invocation)
                return
        self.__invokeFARR(*invocation)

    def __invokeFARR(self, handler, responder, requestID, functionResult, releaseID):
        try:
            handler(responder, requestID, functionResult)
        except Exception as e:
            self.__logger(f'FARR handler failed: {e}\n{traceback.format_exc()}', 'light_red')
        finally:
            if releaseID:
                with self.__requestLock:
                    self.__retrieveRequestID(requestID)

    def __expireRequests(self):
        now = time.monotonic()
        with self.__requestLock:
            expired = [(rid, target) for rid, (target, deadline) in self.__remoteRequests.items() if deadline <= now]
        for rid, target in expired:
            self.__messageInterpreter_FARR(target, (_FAR_TIMEOUT, rid, True), expiryOnly = True)

    #---RID Issuance & Retreival
    def __issueRequestID(self):
        rIDs_avails = self.requestIDs_Availables
        if rIDs_avails: 
            return rIDs_avails.pop()
        else:
            newRequestID = self.requestIDs_nPrepared
            self.requestIDs_nPrepared += 1
            return newRequestID
        
    def __retrieveRequestID(self, requestID):
        rIDs_avails = self.requestIDs_Availables
        if requestID not in rIDs_avails:
            if requestID == self.requestIDs_nPrepared-1 and _RID_INITIALAVAILABLES <= requestID:
                self.requestIDs_nPrepared -= 1
            else: 
                rIDs_avails.add(requestID)
        else:
            self.__logger(message = (f"Unexpected Request ID Retrieval Attempted\n"
                                     f" * RequestID: {requestID}"),
                          color   = 'light_magenta')

    #---MT FAR&FARR Processing
    def processFARs(self):
        #[1]: Instances
        fars_MT     = self.__FARs_MT
        farHandlers = self.__FARHandlers
        logger      = self.__logger
        sendFARR    = self.sendFARR

        while fars_MT:
            #[2-1]: Expected Processing
            try:
                #[2-1-1]: Queue Pop
                requester, functionID, functionParams, requestID = fars_MT.popleft()

                #[2-1-2]: Handler
                farHandler = farHandlers[functionID]
                hFunc, eThread, immedResponse = farHandler
                if hFunc is None: continue

                #[2-1-3]: Parameters
                args = [requester,]
                if requestID is not None:
                    args.append(requestID)
                kwargs = functionParams if isinstance(functionParams, dict) else {}

                #[2-1-4]: Function Execution
                functionResult = hFunc(*args, **kwargs)

                #[2-1-5]: Dispatch Result (If Response Is Needed Immediately And Response Is Expected)
                if immedResponse and requestID is not None:
                    sendFARR(requester, functionResult, requestID)

            #[2-2]: Exception Handling
            except Exception as e:
                logger(message = (f"An Unexpected Error Occurred While Attempting To Process FAR\n"
                                  f" * Error:          {e}\n"
                                  f" * Detailed Trace: {traceback.format_exc()}"),
                       color   = 'light_red')

    def processFARRs(self):
        while self.__FARRs_MT:
            self.__invokeFARR(*self.__FARRs_MT.popleft())
    #Process END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Interfaces -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __splitAddress(self, target):
        if not isinstance(target, str) or not target:
            raise ValueError('Invalid IPC process address')
        program, separator, process = target.partition('/')
        if not separator:
            return None, program
        if not program or not process or '/' in process:
            raise ValueError('Expected an IPC address of the form program/process')
        if program == self.programID:
            return None, process
        if self.__settings is None or program not in self.__settings.peers:
            raise ValueError('IPC peer is not configured')
        return program, process

    def __receiveRemote(self, peer, payload):
        # SocketBridge verifies the shared-key MAC over this exact payload before calling here.
        sender, target, messageType, message, deadline = pickle.loads(payload)
        if not isinstance(sender, str) or not sender or '/' in sender or target not in self.__queues:
            raise ValueError('Invalid remote IPC route')
        if messageType not in (_MESSAGETYPE_PRDEDIT, _MESSAGETYPE_PRDREMOVE, _MESSAGETYPE_FAR, _MESSAGETYPE_FARR):
            raise ValueError('Invalid remote IPC message type')
        if not self.__continueLoop or time.monotonic() >= deadline:
            raise TimeoutError('IPC delivery expired')
        self.__queues[target].put_nowait((f'{peer}/{sender}', messageType, message))

    def __forwardRemote(self, sender, content):
        peer, target, payload, deadline, requestID = content
        if sender not in self.__queues:
            raise ValueError('Unknown local IPC sender')
        try:
            self.__bridge.send(peer, payload, deadline, (sender, target, requestID))
        except Exception as error:
            self.__deliveryFailed(sender, target, requestID, error)

    def __deliveryFailed(self, sender, target, requestID, error):
        self.__logger(f'IPC delivery to {target} could not be confirmed: {error}', 'light_red')
        if requestID is not None and (self.__continueLoop or sender != self.processName):
            try:
                self.__queues[sender].put_nowait((target, _MESSAGETYPE_FARR, (_FAR_DELIVERYFAILED, requestID, True)))
            except (queue.Full, OSError, ValueError) as err:
                self.__logger(f'IPC failure notification to {sender} could not be queued: {err}', 'light_red')

    def __sendMessage(self, targetProcess, msgType, msg, deadline = None):
        try:
            if not self.__continueLoop:
                return False
            peer, process = self.__splitAddress(targetProcess)
            if peer is None:
                self.__queues[process].put((self.processName, msgType, msg))
                return True
            if deadline is None:
                deadline = time.monotonic() + self.__settings.requestTimeout_s
            payload = pickle.dumps((self.processName, process, msgType, msg, deadline), protocol = pickle.HIGHEST_PROTOCOL)
            if len(payload) > self.__settings.maxMessageBytes:
                raise ValueError('IPC payload exceeds maxMessageBytes')
            requestID = msg[2] if msgType == _MESSAGETYPE_FAR else None
            if self.__bridge is None:
                self.__queues['MAIN'].put((self.processName, _MESSAGETYPE_FORWARD,
                                           (peer, targetProcess, payload, deadline, requestID)))
            else:
                self.__bridge.send(peer, payload, deadline, (self.processName, targetProcess, requestID))
            return True
        except Exception as e: 
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Send A Message\n"
                                     f" * Target Process: {targetProcess}\n"
                                     f" * Message Type:   {msgType}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          color   = 'light_red')
            return False

    def formatPRD(self, processName, prdAddress, prdContent):
        try:
            #[1]: Root Target
            remote = '/' in processName
            target = self.__PRD.setdefault(processName, {}) if remote else self.__PRD[processName]
            #[2]: Tuple Or List Address
            if isinstance(prdAddress, (tuple, list)):
                for key in prdAddress[:-1]:
                    target = target.setdefault(key, {}) if remote and isinstance(target, dict) else target[key]
                target[prdAddress[-1]] = prdContent
            #[3]: Singular Address
            else:
                target[prdAddress] = prdContent
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Format PRD\n"
                                     f" * Target Process: {processName}\n"
                                     f" * PRD Address:    {prdAddress}\n"
                                     f" * PRD Content:    {prdContent}\n"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}"),
                          color   = 'light_red')

    def getPRD(self, processName, prdAddress):
        try:
            #[1]: Starting Point
            result = self.__PRD[processName]
            #[2]: Tuple or List Address
            if isinstance(prdAddress, (tuple, list)):
                for key in prdAddress:
                    result = result[key]
                return result
            #[3]: Singular Address
            return result[prdAddress]
        except:
            return _PRD_INVALIDADDRESS

    def sendPRDEDIT(self, targetProcess, prdAddress, prdContent):
        return self.__sendMessage(targetProcess = targetProcess, 
                                  msgType       = _MESSAGETYPE_PRDEDIT, 
                                  msg           = (prdAddress, prdContent))

    def sendPRDREMOVE(self, targetProcess, prdAddress):
        return self.__sendMessage(targetProcess = targetProcess, 
                                  msgType       = _MESSAGETYPE_PRDREMOVE, 
                                  msg           = (prdAddress,))

    def removePRD(self, targetProcess, prdAddress):
        try:
            #[1]: Starting Point
            target = self.__PRD[targetProcess]
            #[2]: Tuple or List Address
            if isinstance(prdAddress, (tuple, list)):
                for key in prdAddress[:-1]:
                    target = target[key]
                del target[prdAddress[-1]]
            #[3]: Singular Address
            else:
                del target[prdAddress]
        except: pass

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler = None, farrHandlerThread = _THREADTYPE_MT):
        #[1]: Handler Thread Check
        if farrHandlerThread not in _THREADTYPES: 
            self.__logger(message = (f"An Unexpected FARR Handler Thread Type Detected While Attempting To Send FAR\n"
                                     f" * FARR Handler Thread: {farrHandlerThread}"),
                          color   = 'light_red')
            return None

        #[2]: Request ID
        if farrHandler is None:
            self.__sendMessage(targetProcess, _MESSAGETYPE_FAR, (functionID, functionParams, None))
            return None
        try:
            peer, _ = self.__splitAddress(targetProcess)
        except ValueError as error:
            self.__logger(str(error), 'light_red')
            return None
        with self.__requestLock:
            if not self.__continueLoop:
                return None
            # Remote IDs must never be recycled: a delayed response may outlive a timeout or restart.
            requestID = self.__issueRequestID() if peer is None else uuid.uuid4().int
            self.__FARRHandlers[requestID] = (farrHandler, farrHandlerThread)
            deadline = None
            if peer is not None:
                deadline = time.monotonic() + self.__settings.requestTimeout_s
                self.__remoteRequests[requestID] = (targetProcess, deadline)

            #[3]: Register before dispatch; roll back before any timeout or response can claim it.
            if self.__sendMessage(targetProcess, _MESSAGETYPE_FAR, (functionID, functionParams, requestID), deadline):
                return requestID
            del self.__FARRHandlers[requestID]
            if peer is None:
                self.__retrieveRequestID(requestID)
            self.__remoteRequests.pop(requestID, None)
        return None
        
    def sendFARR(self, targetProcess, functionResult, requestID, complete = True):
        return self.__sendMessage(targetProcess = targetProcess, 
                                  msgType       = _MESSAGETYPE_FARR, 
                                  msg           = (functionResult, requestID, complete))

    def addFARHandler(self, functionID, handlerFunction, executionThread, immediateResponse = True):
        self.__FARHandlers[functionID] = (handlerFunction, 
                                          executionThread, 
                                          immediateResponse)

    def addDummyFARHandler(self, functionID):
        self.__FARHandlers[functionID] = (None, None, None)

    def removeFARHandler(self, functionID):
        self.__FARHandlers.pop(functionID, None)
    #Interfaces END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
