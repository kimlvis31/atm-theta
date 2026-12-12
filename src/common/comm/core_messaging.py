from common.comm.ipc import _THREADTYPE_MT


class CoreIPC:
    def __init__(self, ipcA, guiRecipient = None):
        self.__ipcA       = ipcA
        self.guiRecipient = guiRecipient

    def __getattr__(self, name):
        return getattr(self.__ipcA, name)

    def __recipient(self, targetProcess):
        return self.guiRecipient if targetProcess == 'GUI' else targetProcess

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler = None, farrHandlerThread = _THREADTYPE_MT):
        #[1]: Only unsolicited GUI notifications depend on an optional connection.
        recipient = self.__recipient(targetProcess)
        if recipient is None:
            return None
        return self.__ipcA.sendFAR(targetProcess     = recipient,
                                   functionID        = functionID,
                                   functionParams    = functionParams,
                                   farrHandler       = farrHandler,
                                   farrHandlerThread = farrHandlerThread)

    def sendPRDEDIT(self, targetProcess, prdAddress, prdContent):
        recipient = self.__recipient(targetProcess)
        if recipient is None:
            return None
        return self.__ipcA.sendPRDEDIT(targetProcess = recipient,
                                       prdAddress    = prdAddress,
                                       prdContent    = prdContent)

    def sendPRDREMOVE(self, targetProcess, prdAddress):
        recipient = self.__recipient(targetProcess)
        if recipient is None:
            return None
        return self.__ipcA.sendPRDREMOVE(targetProcess = recipient,
                                         prdAddress    = prdAddress)
