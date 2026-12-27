import threading
import termcolor
import time
import traceback
import queue
import pickle
import uuid
import math
from collections import deque
from datetime import datetime, timezone, tzinfo
from common import diagnostics as diagnostics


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


def _incident(name, recovered = False, **tags):
    try:
        if diagnostics.enabled():
            (diagnostics.recover if recovered else diagnostics.incident)(name, **tags)
    except Exception:
        pass

_MESSAGETYPE_PRDEDIT     = 0
_MESSAGETYPE_PRDREMOVE   = 1
_MESSAGETYPE_FAR         = 2
_MESSAGETYPE_FARR        = 3
_MESSAGETYPE_FORWARD     = 4
_MESSAGETYPE_REMOTE      = 5
_MESSAGETYPE_PRDSNAPSHOT = 6

_THREADTYPE_MT = 0
_THREADTYPE_AT = 1
_THREADTYPES = (_THREADTYPE_MT, _THREADTYPE_AT)

_RID_INITIALAVAILABLES = 1000

_PRD_INVALIDADDRESS    = '#INVALIDADDRESS#'
_FAR_INVALIDFUNCTIONID = '#INVALIDFUNCTIONID#'
_FAR_DELIVERYFAILED    = '#DELIVERYFAILED#'
_FAR_DELIVERYUNKNOWN   = '#DELIVERYUNKNOWN#'
_FAR_TIMEOUT           = '#TIMEOUT#'

_SECRET_PARAMETERS = {'password', 'passwd', 'secret', 'secretkey', 'authkey', 'apikey', 'apisecret',
                      'token', 'accesstoken', 'refreshtoken', 'controlkey', 'privatekey'}


def _secretParameter(name):
    return isinstance(name, str) and name.lower().replace('_', '') in _SECRET_PARAMETERS


def _sensitiveFAR(functionID, params):
    return functionID in ('addVirtualAccount', 'activateAccountAAF', 'generateAccountInstance') or isinstance(params, dict) and any(_secretParameter(key) for key in params)


def _loggedFARParams(functionID, params):
    if functionID in ('addVirtualAccount', 'activateAccountAAF', 'generateAccountInstance'):
        return '[REDACTED]'
    if isinstance(params, dict):
        return {key: '[REDACTED]' if _secretParameter(key) else value for key, value in params.items()}
    return params


def _farError(error, functionID, params):
    if _sensitiveFAR(functionID, params):
        return type(error).__name__, '[REDACTED]'
    return str(error), traceback.format_exc()


class IPCAssistant:
    #Initialization ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, processName, queues, programID = None, socketConfig = None, remoteReady = True):
        self.processName = processName
        self.__queues    = queues
        self.programID   = programID
        self.__settings  = None
        self.__bridge    = None
        self.__remoteReady = False
        if socketConfig is not None:
            from common.comm.ipc_socket import SocketSettings
            self.__settings = SocketSettings(programID, socketConfig)
            self.programID = self.__settings.programID
        
        #Dictionary Formatting of Internal Fast-Call Functions
        self.__messageInterpreters = {_MESSAGETYPE_PRDEDIT:   self.__messageInterpreter_PRDEDIT,
                                      _MESSAGETYPE_PRDREMOVE: self.__messageInterpreter_PRDREMOVE,
                                      _MESSAGETYPE_FAR:       self.__messageInterpreter_FAR,
                                      _MESSAGETYPE_FARR:      self.__messageInterpreter_FARR,
                                      _MESSAGETYPE_REMOTE:    self.__messageInterpreter_REMOTE}

        #Message Control
        self.__PRD = dict()
        for otherProcessName in [processName for processName in self.__queues if processName != self.processName]: 
            self.__PRD[otherProcessName] = dict()
        self.__FARs_MT      = deque()
        self.__FARRs_MT     = deque()
        self.__FARRs_AT     = deque()
        self.__FARHandlers  = dict()
        self.__FARRHandlers = dict()
        self.__requestLock = threading.RLock()
        self.__sentMessages = 0
        self.__receivedMessages = 0
        self.__remoteRequests = dict()
        self.__remotePRDVersions = dict()
        self.__outgoingPRD = dict()
        self.__prdGeneration = (time.monotonic_ns(), uuid.uuid4().hex)
        self.__expiryStopped = threading.Event()
        self.__thread_RequestExpiry = None

        #RID Control
        self.requestIDs_Availables = set(range(0, _RID_INITIALAVAILABLES))
        self.requestIDs_nPrepared  = len(self.requestIDs_Availables)

        #Assistant Thread
        self.__continueLoop = True
        if self.processName == 'MAIN' and self.__settings is not None:
            self.__messageInterpreters[_MESSAGETYPE_FORWARD] = self.__forwardRemote
        self.__thread_MessageReceiver = threading.Thread(target = self.__receiveMessages, args = (), daemon = False)
        try:
            self.__thread_MessageReceiver.start()
            if self.__settings is not None:
                self.__thread_RequestExpiry = threading.Thread(target = self.__monitorRequests,
                                                                name   = f'IPC-{self.processName}-expiry')
                self.__thread_RequestExpiry.start()
                if remoteReady:
                    self.startRemote()
        except BaseException:
            self.terminate()
            raise
    #Initialization END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Termination ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def terminate(self, timeout_s = 2.0):
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError('IPC termination timeout must be finite and nonnegative')
        deadline = time.monotonic() + timeout_s
        with self.__requestLock:
            self.__continueLoop = False
            self.__remoteReady = False
            pending = tuple(self.__remoteRequests.items())
            for requestID, (target, _) in pending:
                # A dispatched request may already be executing, including after shutdown.
                self.__messageInterpreter_FARR(target, (_FAR_DELIVERYUNKNOWN, requestID, True), deferAT = True)
        self.__expiryStopped.set()
        stopped = True
        if self.__bridge is not None:
            stopped = self.__bridge.close(max(0.0, deadline - time.monotonic()))
        if self.__thread_RequestExpiry is not None and self.__thread_RequestExpiry.ident is not None and self.__thread_RequestExpiry is not threading.current_thread():
            self.__thread_RequestExpiry.join(max(0.0, deadline - time.monotonic()))
            stopped = stopped and not self.__thread_RequestExpiry.is_alive()
        if self.__thread_MessageReceiver.ident is not None and self.__thread_MessageReceiver is not threading.current_thread():
            self.__thread_MessageReceiver.join(max(0.0, deadline - time.monotonic()))
            stopped = stopped and not self.__thread_MessageReceiver.is_alive()
        else:
            stopped = False
        if not stopped:
            self.__logger('IPC termination is incomplete: a running Python handler cannot be forcibly canceled. MT final callbacks require processFARRs().', 'light_red')
        return stopped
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
        #[2]: Message Receiver Thread Loop
        while self.__continueLoop:
            #[2-1]: Expected Handling
            try: 
                self.__processATFARRs()
                processFrom, messageType, messageContent = myQueue.get(timeout = 0.1 if self.__settings is not None else 1)
                if not self.__continueLoop:
                    break
                with self.__requestLock:
                    self.__receivedMessages += 1
                if _diagnosticsEnabled():
                    now = time.monotonic()
                    if now >= getattr(self, '_IPCAssistant__diagnosticQueueAt', 0):
                        self.__diagnosticQueueAt = now+1
                        _diagnostic('ipc_pending_mt_requests', len(self.__FARs_MT), stage = 'receive')
                        _diagnostic('ipc_pending_responses', len(self.__FARRHandlers), stage = 'receive')
                mis[messageType](processFrom, messageContent)
            #[2-2]: On Queue Empty - Simply Ignore (When Queue Timeout Occurs While Being Empty)
            except queue.Empty:
                continue
            #[2-3]: Unexpected Exception (Exception During Loop Discontinuation Can Be Ignored)
            except Exception as e:
                _diagnostic('ipc_errors', stage = 'receive', reason = type(e).__name__)
                if self.__continueLoop:
                    logger(message = (f"An Unexpected Error Occurred While Attempting To Receive Message From The Queue\n"
                                      f" * Error:          {e}\n"
                                      f" * Detailed Trace: {traceback.format_exc()}"),
                           color   = 'light_red')

        # Preserve AT callback affinity; a blocked handler delays these callbacks.
        self.__processATFARRs()
        with self.__requestLock:
            for requestID in self.__FARRHandlers:
                self.__retrieveRequestID(requestID)
            self.__FARRHandlers.clear()
        self.__FARs_MT.clear()

    def __monitorRequests(self):
        while not self.__expiryStopped.wait(0.05):
            self.__expireRequests()

    def __messageInterpreter_REMOTE(self, processName, content):
        messageType, message, deadline = content
        if not self.__remoteReady or time.monotonic() >= deadline:
            _diagnostic('ipc_expired', stage = 'remote_receive')
            return
        if messageType == _MESSAGETYPE_FAR:
            self.__messageInterpreter_FAR(processName, message, deadline)
        elif messageType == _MESSAGETYPE_PRDSNAPSHOT:
            generation, revision, snapshot = message
            if (not isinstance(generation, tuple) or len(generation) != 2
                    or type(generation[0]) is not int or generation[0] < 0 or not isinstance(generation[1], str)
                    or type(revision) is not int or revision < 1 or not isinstance(snapshot, dict)):
                raise ValueError('Invalid remote IPC PRD snapshot')
            previous = self.__remotePRDVersions.get(processName)
            # Loopback programs share the same monotonic clock, including across restarts.
            if previous is not None and generation < previous[0]:
                return
            if previous is None or generation != previous[0] or revision > previous[1]:
                self.__PRD[processName] = snapshot
                self.__remotePRDVersions[processName] = (generation, revision)
        else:
            self.__messageInterpreters[messageType](processName, message)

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
    def __messageInterpreter_FAR(self, processName, content, deadline = None):
        #[1]: Identity
        requester = processName
        functionID, functionParams, requestID = content
        if deadline is not None and time.monotonic() >= deadline:
            _diagnostic('ipc_expired', stage = 'far_receive')
            return
        if functionID == 'getLocalIPCStatus':
            allowed = requester == 'MAIN' and type(functionParams) is dict and not functionParams
            result = self.getLocalIPCStatus() if allowed else _FAR_INVALIDFUNCTIONID
            if requestID is not None:
                self.sendFARR(requester, result, requestID)
            return

        #[2]: Function ID Check
        farHandler = self.__FARHandlers.get(functionID, None)
        if farHandler is None:
            if requestID is not None: self.sendFARR(requester, _FAR_INVALIDFUNCTIONID, requestID)
            self.__logger(message = (f"A FAR For An Unregistered Function ID Detected\n"
                                     f" * Requester:       {requester}\n"
                                     f" * Function ID:     {functionID}\n"
                                     f" * Function Params: {_loggedFARParams(functionID, functionParams)}\n"
                                     f" * Request ID:      {requestID}"),
                          color   = 'light_red')
            return
            
        #[3]: FAR Handling
        hFunc, eThread, immedResponse = farHandler
        if hFunc is None: return
        #---[3-1]: Handle On Main Thread - Add To Queue
        if eThread == _THREADTYPE_MT: 
            invocation = (processName, functionID, functionParams, requestID, deadline)
            if _diagnosticsEnabled():
                now = time.monotonic()
                if now >= getattr(self, '_IPCAssistant__diagnosticFARAt', 0):
                    self.__diagnosticFARAt = now+1
                    samples = getattr(self, '_IPCAssistant__diagnosticFARQueued', None)
                    if samples is None:
                        samples = self.__diagnosticFARQueued = {}
                    if len(samples) < 256:
                        samples[id(invocation)] = now
            self.__FARs_MT.append(invocation)

        #---[3-2]: Handle On Assistant Thread - Handle Now
        elif eThread == _THREADTYPE_AT:
            try:
                #[2-1-3]: Parameters
                args = [requester,]
                if requestID is not None:
                    args.append(requestID)
                kwargs = functionParams if isinstance(functionParams, dict) else {}

                #[2-1-4]: Function Execution
                if deadline is not None and (not self.__continueLoop or time.monotonic() >= deadline):
                    return
                functionResult = hFunc(*args, **kwargs)

                #[2-1-5]: Dispatch Result (If Response Is Needed Immediately And Response Is Expected)
                if immedResponse and requestID is not None:
                    self.sendFARR(requester, functionResult, requestID)
            except Exception as e:
                detail, trace = _farError(e, functionID, functionParams)
                self.__logger(message = (f"An Unexpected Error Occurred While Processing A FAR on Assistant Thread\n"
                                        f" * Error:          {detail}\n"
                                        f" * Detailed Trace: {trace}"),
                              color   = 'light_red')

    #---FARR
    def __messageInterpreter_FARR(self, processName, content, expiryOnly = False, deferAT = False):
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
            if deferAT:
                self.__FARRs_AT.append(invocation)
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
        if expired:
            _diagnostic('ipc_response_timeouts', len(expired), stage = 'far')
        for rid, target in expired:
            self.__messageInterpreter_FARR(target, (_FAR_TIMEOUT, rid, True), expiryOnly = True, deferAT = True)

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
            # Keep the high-water mark monotonic so canceled IDs cannot be issued again.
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
                invocation = fars_MT.popleft()
                requester, functionID, functionParams, requestID, deadline = invocation
                samples = getattr(self, '_IPCAssistant__diagnosticFARQueued', None)
                if samples:
                    queued = samples.pop(id(invocation), None)
                    if queued is not None:
                        _diagnostic('ipc_mt_queue_wait_ms', max(0, time.monotonic()-queued)*1000, stage = 'far')
                if deadline is not None and (not self.__continueLoop or time.monotonic() >= deadline):
                    continue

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
                if deadline is not None and (not self.__continueLoop or time.monotonic() >= deadline):
                    continue
                functionResult = hFunc(*args, **kwargs)

                #[2-1-5]: Dispatch Result (If Response Is Needed Immediately And Response Is Expected)
                if immedResponse and requestID is not None:
                    sendFARR(requester, functionResult, requestID)

            #[2-2]: Exception Handling
            except Exception as e:
                detail, trace = _farError(e, functionID, functionParams)
                logger(message = (f"An Unexpected Error Occurred While Attempting To Process FAR\n"
                                  f" * Error:          {detail}\n"
                                  f" * Detailed Trace: {trace}"),
                       color   = 'light_red')

    def processFARRs(self):
        while True:
            with self.__requestLock:
                if not self.__FARRs_MT:
                    return
                invocation = self.__FARRs_MT.popleft()
            self.__invokeFARR(*invocation)

    def __processATFARRs(self):
        while True:
            with self.__requestLock:
                if not self.__FARRs_AT:
                    return
                invocation = self.__FARRs_AT.popleft()
            self.__invokeFARR(*invocation)
    #Process END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    #Interfaces -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def __queueSize(mailbox):
        try:
            underlying = mailbox if hasattr(mailbox, 'qsize') else getattr(mailbox, 'queue', mailbox)
            return max(0, underlying.qsize())
        except (AttributeError, NotImplementedError, OSError, ValueError):
            return None

    def getLocalIPCStatus(self):
        with self.__requestLock:
            return dict(processName = self.processName, running = self.__continueLoop,
                        remoteReady = self.__remoteReady, sentMessages = self.__sentMessages,
                        receivedMessages = self.__receivedMessages, pendingRequests = len(self.__FARRHandlers),
                        pendingMTRequests = len(self.__FARs_MT),
                        estimatedQueueSize = self.__queueSize(self.__queues[self.processName]))

    def getIPCStatus(self):
        result = self.getLocalIPCStatus()
        result['programID'] = self.programID
        result['localQueues'] = {name: dict(estimatedSize = self.__queueSize(mailbox))
                                 for name, mailbox in self.__queues.items()}
        for name, mailbox in self.__queues.items():
            active = getattr(mailbox, 'active', None)
            if active is not None and type(getattr(active, 'value', None)) in (bool, int):
                result['localQueues'][name]['active'] = bool(active.value)
        result['transport'] = self.__bridge.getStatus() if self.__bridge is not None else None
        return result

    def probePeers(self, peer = None):
        if peer is not None and (not isinstance(peer, str) or self.__settings is None or peer not in self.__settings.peers):
            raise ValueError('IPC peer is not configured')
        if self.__bridge is None or not self.__continueLoop or not self.__remoteReady:
            return 0
        return self.__bridge.probePeers(peer)

    def startRemote(self):
        # Applications defer this until all local handlers and managers are ready.
        with self.__requestLock:
            if not self.__continueLoop:
                return False
            if self.__settings is None:
                return True
            if self.__remoteReady:
                return True
            self.__remoteReady = True
            try:
                if self.processName == 'MAIN':
                    from common.comm.ipc_socket import SocketBridge
                    self.__bridge = SocketBridge(self.__settings, self.__receiveRemote, self.__deliveryFailed,
                                                 lambda message: self.__logger(message, 'light_red'), self.__resyncPRD,
                                                 lambda: self.__continueLoop and self.__remoteReady)
            except BaseException:
                self.__remoteReady = False
                raise
        return True

    def stopRemote(self):
        # Shutdown can continue draining local queues without admitting remote
        # requests during a potentially long Research save.
        with self.__requestLock:
            self.__remoteReady = False

    def requesterMatches(self, requester, processName, allowedPrograms = ()):
        # The role check must not discard the program identity used to route replies.
        if not isinstance(requester, str) or not isinstance(processName, str) or not processName or '/' in processName:
            return False
        if requester == processName:
            return True
        if isinstance(allowedPrograms, str):
            allowedPrograms = (allowedPrograms,)
        program, separator, process = requester.partition('/')
        return bool(separator and process == processName and program in allowedPrograms
                    and self.__settings is not None and program in self.__settings.peers)

    def __splitAddress(self, target):
        if not isinstance(target, str) or not target:
            raise ValueError('Invalid IPC process address')
        program, separator, process = target.partition('/')
        if not separator:
            return None, program
        if not program or not process or '/' in process or len(process.encode('utf-8')) > 255:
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
        if messageType not in (_MESSAGETYPE_PRDEDIT, _MESSAGETYPE_PRDREMOVE, _MESSAGETYPE_FAR, _MESSAGETYPE_FARR, _MESSAGETYPE_PRDSNAPSHOT):
            raise ValueError('Invalid remote IPC message type')
        if type(deadline) not in (float, int) or not math.isfinite(deadline):
            raise ValueError('Invalid remote IPC deadline')
        if not self.__continueLoop or not self.__remoteReady or time.monotonic() >= deadline:
            raise TimeoutError('IPC delivery expired')
        self.__queues[target].put_nowait((f'{peer}/{sender}', _MESSAGETYPE_REMOTE, (messageType, message, deadline)))
        _diagnostic('ipc_received_bytes', len(payload), stage = 'remote')
        _incident('ipc_delivery_failure', recovered = True, stage = 'remote')

    def __snapshotPayload(self, sender, target, revision, snapshot, deadline):
        message = (self.__prdGeneration, revision, snapshot)
        payload = pickle.dumps((sender, target, _MESSAGETYPE_PRDSNAPSHOT, message, deadline), protocol = pickle.HIGHEST_PROTOCOL)
        if len(payload) > self.__settings.maxMessageBytes:
            raise ValueError('IPC PRD snapshot exceeds maxMessageBytes')
        return payload

    def __retainPRD(self, peer, sender, target, messageType, message, deadline):
        # Retain desired state only. Commands and their responses are never replayed.
        key = (peer, sender, target)
        message = pickle.loads(pickle.dumps(message, protocol = pickle.HIGHEST_PROTOCOL))
        with self.__requestLock:
            revision, previous, _ = self.__outgoingPRD.get(key, (0, {}, 0))
            snapshot = pickle.loads(pickle.dumps(previous, protocol = pickle.HIGHEST_PROTOCOL))
            address = message[0]
            path = address if isinstance(address, (tuple, list)) else (address,)
            if not path:
                raise ValueError('Invalid IPC PRD address')
            destination = snapshot
            for field in path[:-1]:
                destination = destination.setdefault(field, {})
            if messageType == _MESSAGETYPE_PRDEDIT:
                destination[path[-1]] = message[1]
            else:
                destination.pop(path[-1], None)
            payload = self.__snapshotPayload(sender, target, revision + 1, snapshot, deadline)
            routes = [entry for route, entry in self.__outgoingPRD.items() if route[0] == peer and route != key]
            if len(routes) >= 256 or sum(size for _, _, size in routes) + len(payload) > self.__settings.maxMessageBytes:
                raise ValueError('IPC retained PRD state exceeds the per-peer route/byte limit')
            self.__outgoingPRD[key] = (revision + 1, snapshot, len(payload))
        return payload

    def __resyncPRD(self, peer):
        with self.__requestLock:
            states = [(sender, target, revision, snapshot) for (program, sender, target), (revision, snapshot, _) in self.__outgoingPRD.items()
                      if program == peer]
            deadline = time.monotonic() + self.__settings.requestTimeout_s
            return [(self.__snapshotPayload(sender, target, revision, snapshot, deadline), deadline)
                    for sender, target, revision, snapshot in states]

    def __forwardRemote(self, sender, content):
        peer, target, payload, deadline, requestID = content
        if sender not in self.__queues:
            raise ValueError('Unknown local IPC sender')
        try:
            if self.__bridge is None or not self.__remoteReady:
                raise ConnectionError('IPC remote endpoint is not ready')
            payloadSender, process, messageType, message, payloadDeadline = pickle.loads(payload)
            if payloadSender != sender or target != f'{peer}/{process}' or payloadDeadline != deadline:
                raise ValueError('Invalid forwarded IPC route')
            if messageType in (_MESSAGETYPE_PRDEDIT, _MESSAGETYPE_PRDREMOVE):
                payload = self.__retainPRD(peer, sender, process, messageType, message, deadline)
            self.__bridge.send(peer, payload, deadline, (sender, target, requestID))
        except Exception as error:
            self.__deliveryFailed(sender, target, requestID, error)

    def __deliveryFailed(self, sender, target, requestID, error):
        _diagnostic('ipc_errors', stage = 'delivery', reason = type(error).__name__)
        _incident('ipc_delivery_failure', stage = 'remote')
        from common.comm.ipc_socket import DeliveryUnknown
        result = _FAR_DELIVERYUNKNOWN if isinstance(error, DeliveryUnknown) else _FAR_DELIVERYFAILED
        self.__logger(f'IPC delivery to {target} could not be confirmed: {error}', 'light_red')
        if requestID is not None and (self.__continueLoop or sender != self.processName):
            try:
                self.__queues[sender].put_nowait((target, _MESSAGETYPE_FARR, (result, requestID, True)))
            except (queue.Full, OSError, ValueError) as err:
                self.__logger(f'IPC failure notification to {sender} could not be queued: {err}', 'light_red')

    def __sendMessage(self, targetProcess, msgType, msg, deadline = None):
        try:
            if not self.__continueLoop:
                return False
            peer, process = self.__splitAddress(targetProcess)
            if peer is None:
                self.__queues[process].put((self.processName, msgType, msg))
                with self.__requestLock:
                    self.__sentMessages += 1
                return True
            if not self.__remoteReady:
                raise ConnectionError('IPC remote endpoint is not ready')
            if deadline is None:
                deadline = time.monotonic() + self.__settings.requestTimeout_s
            payload = pickle.dumps((self.processName, process, msgType, msg, deadline), protocol = pickle.HIGHEST_PROTOCOL)
            _diagnostic('ipc_remote_serialized_bytes', len(payload), stage = 'remote')
            if len(payload) > self.__settings.maxMessageBytes:
                raise ValueError('IPC payload exceeds maxMessageBytes')
            requestID = msg[2] if msgType == _MESSAGETYPE_FAR else None
            if self.__bridge is None:
                self.__queues['MAIN'].put((self.processName, _MESSAGETYPE_FORWARD,
                                           (peer, targetProcess, payload, deadline, requestID)))
            else:
                if msgType in (_MESSAGETYPE_PRDEDIT, _MESSAGETYPE_PRDREMOVE):
                    payload = self.__retainPRD(peer, self.processName, process, msgType, msg, deadline)
                self.__bridge.send(peer, payload, deadline, (self.processName, targetProcess, requestID))
            with self.__requestLock:
                self.__sentMessages += 1
            return True
        except Exception as e:
            _diagnostic('ipc_errors', stage = 'send', reason = type(e).__name__)
            if msgType == _MESSAGETYPE_FAR and isinstance(msg, (tuple, list)) and len(msg) == 3:
                detail, trace = _farError(e, msg[0], msg[1])
            else:
                detail, trace = str(e), traceback.format_exc()
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting To Send A Message\n"
                                     f" * Target Process: {targetProcess}\n"
                                     f" * Message Type:   {msgType}\n"
                                     f" * Error:          {detail}\n"
                                     f" * Detailed Trace: {trace}"),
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
        
    def cancelFAR(self, requestID):
        #[1]: Detach local callbacks, including responses already queued for execution.
        # A dispatched request can still reply: canceled local IDs must never be recycled.
        with self.__requestLock:
            found = self.__FARRHandlers.pop(requestID, None) is not None
            self.__remoteRequests.pop(requestID, None)
            for callbacks in (self.__FARRs_MT, self.__FARRs_AT):
                retained = [invocation for invocation in callbacks if invocation[2] != requestID]
                found = found or len(retained) != len(callbacks)
                callbacks.clear()
                callbacks.extend(retained)
            if found:
                self.requestIDs_Availables.discard(requestID)
            return found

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
