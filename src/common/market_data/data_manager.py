#Python Modules
import json
import time


class BaseDataManager:
    #Manager Initialization -----------------------------------------------------------------------------
    def __init__(self, path_project, ipcA, recipientProcesses = None):
        #[1]: Every manager owns its workers and process state independently.
        self.path_project      = path_project
        self.ipcA              = ipcA
        self._workers          = dict()
        self._processContinue  = True
        self.recipientProcesses = tuple(name for name in (recipientProcesses or ()) if name not in ('MAIN', 'DATAMANAGER'))

    def _startWorkers(self, workers):
        #[1]: Derived managers construct fully initialized workers before starting.
        self._workers = workers
        try:
            for worker in workers.values():
                worker.start()
            while any(not worker.initialTaskComplete() for worker in workers.values()):
                for worker in workers.values():
                    if getattr(worker, 'initializationError', None) is not None:
                        raise RuntimeError('Market database initialization failed') from worker.initializationError
                time.sleep(0.01)
        except BaseException:
            self.terminate(None)
            raise

    def start(self):
        while self._processContinue:
            self.ipcA.processFARs()
            self.ipcA.processFARRs()
            time.sleep(0.001)

    def terminate(self, requester):
        self._processContinue = False
        for worker in self._workers.values():
            worker.terminate()

    def fetchMarketData(self, symbol, target, fetchRange):
        return self._workers['market'].fetchMarketData(symbol, target, fetchRange)

    @staticmethod
    def readDatabaseConfig(configPath):
        #[1]: Preserve the existing credentials; reading never rewrites configuration.
        with open(configPath, 'r', encoding = 'utf-8') as stream:
            config = json.load(stream)
        if not isinstance(config, dict):
            raise ValueError('Data manager configuration must be an object')
        for field in ('pg_dbName', 'pg_user', 'pg_password'):
            if not isinstance(config.get(field), str) or not config[field]:
                raise ValueError(f'Missing database configuration: {field}')
        return config.copy()
