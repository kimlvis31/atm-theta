#ATM Modules
from common.market_data.data_manager import BaseDataManager
from common.market_data.reader import readDatabaseEndpoint
from research.core.market_data import market

#Python Modules
import os


class DataManager(BaseDataManager):
    def __init__(self, path_project, ipcA, recipientProcesses = None):
        #[1]: Read the existing database configuration without modifying it.
        super().__init__(path_project, ipcA, recipientProcesses)
        configPath = os.path.join(path_project, 'sys', 'configs', 'research', 'core', 'dmConfig.config')
        if not os.path.isfile(configPath):
            configPath = os.path.join(path_project, 'sys', 'configs', 'live', 'core', 'dmConfig.config')
        dmConfig = self.readDatabaseConfig(configPath)
        endpoint = readDatabaseEndpoint(path_project)

        #[2]: Research owns an independent read-only market worker and pool.
        worker = market.Worker(path_project       = path_project,
                               dmConfig           = dmConfig,
                               ipcA               = ipcA,
                               portNumber         = endpoint['port'],
                               host               = endpoint['host'],
                               recipientProcesses = self.recipientProcesses)
        self._startWorkers({'market': worker})
