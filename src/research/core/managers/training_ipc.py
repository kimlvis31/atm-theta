"""Marshal training callbacks without running the IPC event loop off its owner thread."""
import itertools
import inspect


class StoreIPC:
    def __init__(self, trainingIPC):
        self.trainingIPC = trainingIPC

    def addFARHandler(self, functionID, handler, **options):
        self.trainingIPC.storeHandlers[functionID] = handler

    def sendFARR(self, targetProcess, requestID, functionResult, **options):
        handler = self.trainingIPC.storeCallbacks.pop(requestID, None)
        if handler is not None:
            self.trainingIPC.commands.put((handler, {'responder': 'MODELSTORE', 'requestID': requestID, 'functionResult': functionResult}))

    def __getattr__(self, name):
        return getattr(self.trainingIPC.ipcA, name)


class TrainingIPC:
    def __init__(self, ipcA, commands):
        self.ipcA           = ipcA
        self.commands       = commands
        self.storeHandlers  = {}
        self.storeCallbacks = {}
        self.requestIDs     = itertools.count()
        self.storeIPC       = StoreIPC(self)

    def __getattr__(self, name):
        return getattr(self.ipcA, name)

    def addFARHandler(self, functionID, handler, **options):
        signature = inspect.signature(handler)
        def execute(arguments):
            try:
                result = handler(**arguments)
            except Exception as error:
                result = {'result': False, 'message': str(error)}
            if arguments.get('requestID') is not None:
                self.ipcA.sendFARR(targetProcess = arguments['requester'], requestID = arguments['requestID'], functionResult = result)
        def enqueue(*args, **kwargs):
            arguments = signature.bind(*args, **kwargs).arguments
            self.commands.put((execute, {'arguments': arguments}))
        options['immediateResponse'] = False
        self.ipcA.addFARHandler(functionID, enqueue, **options)

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler, **options):
        if targetProcess == 'MODELSTORE':
            requestID = next(self.requestIDs)
            if farrHandler is not None:
                self.storeCallbacks[requestID] = farrHandler
            handler = self.storeHandlers[functionID]
            arguments = dict(functionParams or {}, requester = 'TRADEMANAGER')
            if 'requestID' in inspect.signature(handler).parameters:
                arguments['requestID'] = requestID
            handler(**arguments)
            return requestID
        if farrHandler is not None:
            callback = farrHandler
            def onResponse(responder, requestID, functionResult):
                self.commands.put((callback, {'responder': responder, 'requestID': requestID, 'functionResult': functionResult}))
            farrHandler = onResponse
        return self.ipcA.sendFAR(targetProcess = targetProcess, functionID = functionID,
                                 functionParams = functionParams, farrHandler = farrHandler, **options)
