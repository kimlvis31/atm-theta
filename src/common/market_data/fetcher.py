class MarketDataFetchHandler:
    def __init__(self, ipcA, executionThread, executorProvider, fetchFunction, onError, canSubmit = None,
                 functionID = 'fetchMarketData'):
        self.__ipcA             = ipcA
        self.__executorProvider = executorProvider
        self.__fetchFunction    = fetchFunction
        self.__onError          = onError
        self.__canSubmit        = canSubmit
        #[1]: Register at construction time, matching each worker's existing setup position.
        ipcA.addFARHandler(functionID, self.__far_fetchMarketData,
                           executionThread = executionThread, immediateResponse = False)

    def __executeFetch(self, requester, requestID, symbol, target, fetchRange):
        try:
            result = self.__fetchFunction(symbol, target, fetchRange)
        except Exception as error:
            self.__onError(error)
            result = {'result': 'UEO', 'data': None}
        self.__ipcA.sendFARR(targetProcess = requester, functionResult = result,
                             requestID = requestID, complete = True)

    def __far_fetchMarketData(self, requester, requestID, symbol, target, fetchRange):
        #[1]: Resolve the worker-owned executor only when a request can be submitted.
        if self.__canSubmit is not None and not self.__canSubmit():
            return
        self.__executorProvider().submit(self.__executeFetch, requester, requestID, symbol, target, fetchRange)
