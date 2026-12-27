#ATM Modules
from common.comm import ipc
from common.market_data.data_manager import BaseDataManager
from common import program_config
from live.core.market_data import market

#Python Modules
import time
import os
import termcolor
import json
import traceback
import subprocess
import platform
import socket
import psutil
from datetime import datetime
from pathlib import Path

#Constants
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

PGSQLDOCKERCONTAINERNAME = 'atmTheta'


def _validatePostgresMemory(memoryLimit, sharedBuffer, capacity = None):
    if type(memoryLimit) is not int or memoryLimit < 1 or type(sharedBuffer) is not int or sharedBuffer < 1:
        raise ValueError('PostgreSQL memory settings must be positive integer GiB values')
    if sharedBuffer >= memoryLimit:
        raise ValueError('PostgreSQL shared buffers must be smaller than the container memory limit')
    if capacity is not None and (type(capacity) is not int or capacity <= 0 or memoryLimit * 1024 ** 3 > capacity):
        raise ValueError('PostgreSQL container memory limit exceeds the available host or Docker memory capacity')


class DataManager(BaseDataManager):
    #Manager Initialization -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __init__(self, path_project, ipcA, recipientProcesses = None):
        #[1]: Shared lifecycle is initialized before any derived worker setup.
        super().__init__(path_project, ipcA, recipientProcesses)
        self.path_dbFolder = os.path.join(path_project, 'sys', 'data', 'common', 'market')

        #[2]: Live alone owns database administration and collection.
        self.__config_DataManager = None
        self.__readDataManagerConfig()
        pgPortNumber = self.__setupDocker()
        if pgPortNumber is None:
            raise RuntimeError('Live market database setup failed')
        self.__saveDatabaseEndpoint(pgPortNumber)

        #[3]: Account, simulation, and neural data belong to their runtime owners.
        worker = market.Worker(path_project       = path_project,
                               dmConfig           = self.__config_DataManager,
                               ipcA               = ipcA,
                               portNumber         = pgPortNumber,
                               recipientProcesses = self.recipientProcesses)
        self._startWorkers({'market': worker})
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', prdAddress = 'CONFIGURATION', prdContent = self.__config_DataManager.copy())
        self.ipcA.addFARHandler('updateConfiguration', self.__far_updateConfiguration, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

    #Manager Initialization END ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    


    
    #Docker Setup -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __getUnavailablePortNumberRanges(self):
        unavailablePortRanges = []
        #[1]: If Windows, Check For Winnat Excluded Port Ranges
        if platform.system() == "Windows":
            try:
                response = subprocess.run(args           = ["netsh", "interface", "ipv4", "show", "excludedportrange", "protocol=tcp"],
                                          capture_output = True, 
                                          text           = True,
                                          errors         = 'ignore',
                                          check          = False)
                for line in response.stdout.splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        unavailablePortRange = (int(parts[0]), int(parts[1]))
                        unavailablePortRanges.append(unavailablePortRange)
            except Exception as e:
                print(termcolor.colored((f"    * An Unexpected Error Occurred While Attempting Parse Winnat Excluded Port Ranges.\n"
                                         f"      * Error:          {e}\n"
                                         f"      * Detailed Trace: {traceback.format_exc()}"
                                         ),
                                        'light_red'))
        #[2]: Return Unavailable Port Number Ranges
        return unavailablePortRanges
    
    def __isPortNumberAvailable(self, portNumber, unavailablePortRanges = None):
        #[1]: Check If The Port Number Is Within The Unavailable Port Ranges
        if unavailablePortRanges is not None:
            if any(start <= portNumber <= end for start, end in unavailablePortRanges):
                return False

        #[2]: Attempt Port Binding To Check Availability
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('0.0.0.0', portNumber))
                return True
            except OSError:
                return False

    def __getAvailablePortNumber(self):
        #[1]: Search For Available Ports In Range (10000 ~ 49151)
        unavailablePortRanges = self.__getUnavailablePortNumberRanges()
        portNumber = 10000
        while portNumber <= 49151:
            if self.__isPortNumberAvailable(portNumber = portNumber, unavailablePortRanges = unavailablePortRanges):
                return portNumber
            else:
                portNumber += 1

        #[2]: Return None To Indicate No Port Number Being Found
        return None
    
    def __removeDockerContainer(self):
        subprocess.run(args = ["docker", "rm", "-f", PGSQLDOCKERCONTAINERNAME],
                       capture_output = True,
                       text           = True,
                       check          = True)

    def __createDockerContainer(self, portNumber):
        #[1]: Instances
        dmConfig = self.__config_DataManager
        # Docker Desktop may expose less RAM than the physical host. Check both
        # only when creating a container; existing containers keep their setup.
        response = subprocess.run(args = ['docker', 'info', '--format', '{{.MemTotal}}'],
                                  capture_output = True, text = True, check = True, timeout = 5)
        try:
            dockerMemory = int(response.stdout.strip())
        except (ValueError, TypeError):
            raise ValueError('Docker daemon memory capacity is unavailable') from None
        _validatePostgresMemory(dmConfig['pg_memoryLimit'], dmConfig['pg_sharedBuffer'],
                                min(psutil.virtual_memory().total, dockerMemory))

        #[2]: Docker Container Creation
        subprocess.run(args = ["docker", "run", "-d",
                               "--name", PGSQLDOCKERCONTAINERNAME,
                               "-m", f"{dmConfig['pg_memoryLimit']}g",
                               "-p", f"{portNumber}:5432",
                               "-e", f"POSTGRES_USER={dmConfig['pg_user']}",
                               "-e", f"POSTGRES_PASSWORD={dmConfig['pg_password']}",
                               "-e", f"POSTGRES_DB={dmConfig['pg_dbName']}",
                               "-e", "POSTGRES_HOST_AUTH_METHOD=scram-sha-256",
                               "--restart", "always",
                               "-v", f"{dmConfig['pg_directory']}:/var/lib/postgresql/data",
                               "timescale/timescaledb:latest-pg17",
                               "-c", "shared_preload_libraries=timescaledb",
                               "-c", f"shared_buffers={dmConfig['pg_sharedBuffer']}GB"
                              ], 
                       capture_output = True,
                       check          = True)
        
    def __startDockerContainer(self):
        subprocess.run(args           = ["docker", "start", PGSQLDOCKERCONTAINERNAME], 
                       capture_output = True,
                       check          = True)
        
    def __setupDocker(self):
        #[1]: Attempt To Setup Docker
        try:
            #[1-1]: Check If ATMTHETA Container Exists
            response = subprocess.run(args           = ["docker", "ps", "-a", "--filter", f"name={PGSQLDOCKERCONTAINERNAME}", "--format", "{{.Names}}"],
                                      capture_output = True, 
                                      text           = True, 
                                      check          = True)
            containerExists = (PGSQLDOCKERCONTAINERNAME in response.stdout.splitlines())

            #[1-2]: If Container Exists, Check If It Is Running.
            if containerExists:
                print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Is Found!")
                #[1-2-1]: Get Status
                response = subprocess.run(args           = ["docker", "inspect", "--format", "{{.State.Status}}", PGSQLDOCKERCONTAINERNAME], 
                                          capture_output = True, 
                                          text           = True,
                                          check          = True)
                containerRunning = (response.stdout.strip() == 'running')

                #[1-2-2]: Get Port Number
                response = subprocess.run(["docker", "inspect", "--format", '{{(index (index .HostConfig.PortBindings "5432/tcp") 0).HostPort}}', PGSQLDOCKERCONTAINERNAME], capture_output=True, text=True)
                portNumber = int(response.stdout.strip())

                #[1-2-3]: If The Container Is Not Running, Check Used Port Number Availability. Recreate The Container If Taken, And Start Otherwise
                if not containerRunning:
                    print(f"    * The Docker Container Is Not Running. Checking The Port Number Availability...")
                    portTaken             = False
                    unavailablePortRanges = self.__getUnavailablePortNumberRanges()
                    #[1-3-3-1]: Check Within The Unavailable Port Ranges
                    if any(start <= portNumber <= end for start, end in unavailablePortRanges):
                        print(f"    * The Port Number Of The Docker Container Is Taken (Likely By 'Winnat' If In Windows Environment). The Container Will Be Recreated!")
                        portTaken = True
                    #[1-3-3-2]: Check If The Port Is Available By Attempting Binding
                    elif not self.__isPortNumberAvailable(portNumber = portNumber, unavailablePortRanges = None):
                        print(f"    * The Port Number Of The Docker Container Is Unavailable. The Container Will Be Recreated!")
                        portTaken = True
                    #[1-3-3-3]: If The Port Is Taken, 
                    if portTaken:
                        print(f"    * Creating Docker Container '{PGSQLDOCKERCONTAINERNAME}'...")
                        self.__removeDockerContainer()
                        portNumber = self.__getAvailablePortNumber()
                        self.__createDockerContainer(portNumber = portNumber)
                        print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Created! Starting...")
                        time.sleep(15)
                    else:
                        print(f"    * Starting The Docker Container...")
                        self.__startDockerContainer()
                        time.sleep(10)

            #[1-3]: Container Not Found. Create It And Start "netsh", "interface", "ipv4", "show", "excludedportrange", "protocol=tcp"
            else:
                print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Not Found, Creating...")
                portNumber = self.__getAvailablePortNumber()
                self.__createDockerContainer(portNumber = portNumber)
                print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Created! Starting...")
                time.sleep(15)
                
            #[1-4]: Wait Until The Container Is Started
            while True:
                response = subprocess.run(args           = ["docker", "inspect", "-f", "{{.State.Status}}", PGSQLDOCKERCONTAINERNAME], 
                                          capture_output = True, 
                                          text           = True)
                if response.stdout.strip() == "running":
                    print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Is Running!")
                    break
                else: time.sleep(1)

            #[1-5]: Return The Port Number
            print(f"    * Docker Container '{PGSQLDOCKERCONTAINERNAME}' Setup Complete! (Port Number: {portNumber})")
            return portNumber

        #[2]: Exception Handling
        except Exception as e:
            errorText = f'Docker command failed (exit code {e.returncode})' if isinstance(e, subprocess.CalledProcessError) else str(e)
            traceText = ''.join(traceback.format_tb(e.__traceback__))
            for field in ('pg_password', 'pg_readPassword'):
                secret = self.__config_DataManager.get(field)
                if isinstance(secret, str) and secret:
                    errorText = errorText.replace(secret, '<redacted>')
                    traceText = traceText.replace(secret, '<redacted>')
            print(termcolor.colored((f"    * An Unexpected Error Occurred While Attempting To Setup Docker Container. Make Sure Docker Desktop Is Running.\n"
                                     f"      * Error:          {errorText}\n"
                                     f"      * Detailed Trace: {traceText}"
                                     ),
                                     'light_red'))
            return None
    #Docker Setup -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #Manager Internal Functions -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __saveDatabaseEndpoint(self, portNumber):
        #[1]: Keep the effective port in the common system file only.
        configPath = Path(self.path_project) / 'sys' / 'configs' / 'common' / 'system.config'
        with program_config._configLock():
            config = program_config._readConfig(configPath)
            endpoint = {'host': 'localhost', 'port': portNumber}
            if config.get('marketDB') != endpoint:
                config['marketDB'] = endpoint
                program_config._writeConfig(configPath, config)

    def __readDataManagerConfig(self):
        #[1]: Configuration File Read
        try:
            config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'dmConfig.config')
            with open(config_dir, 'r') as f:
                config_loaded = json.load(f)
        except: 
            config_loaded = dict()

        #[2]: Contents Verification
        #---[2-1]: Print_Update
        print_update = config_loaded.get('print_Update', True)
        if not isinstance(print_update, bool): print_update = True
        #---[2-2]: Print_Warning
        print_warning = config_loaded.get('print_Warning', True)
        if not isinstance(print_warning, bool): print_warning = True
        #---[2-3]: Print_Error
        print_error = config_loaded.get('print_Error', True)
        if not isinstance(print_error, bool): print_error = True
        #---[2-4]: PostgreSQL DBName
        pg_dbName = config_loaded.get('pg_dbName', 'atm_theta')
        if not isinstance(pg_dbName, str): pg_dbName = 'atm_theta'
        #---[2-5]: PostgreSQL User
        pg_user = config_loaded.get('pg_user', 'atm_theta')
        if not isinstance(pg_user, str): pg_user = 'atm_theta'
        #---[2-6]: PostgreSQL Password
        pg_password = config_loaded.get('pg_password', 'atmThetaDefault')
        if not isinstance(pg_password, str): pg_password = 'atmThetaDefault'
        #---[2-7]: PostgreSQL Directory
        pg_directory = config_loaded.get('pg_directory', "C:/ATMTheta/db_data")
        if not isinstance(pg_directory, str): pg_directory = "C:/ATMTheta/db_data"
        #---[2-8]: PostgreSQL Container Memory Limit
        pg_memoryLimit = config_loaded.get('pg_memoryLimit', 4)
        if type(pg_memoryLimit) is not int: pg_memoryLimit = 4
        pg_memoryLimit = max(pg_memoryLimit, 1)
        #---[2-9]: PostgreSQL Container Shared Buffer
        pg_sharedBuffer = config_loaded.get('pg_sharedBuffer', 1)
        if type(pg_sharedBuffer) is not int: pg_sharedBuffer = 1
        pg_sharedBuffer = max(pg_sharedBuffer, 1)
        _validatePostgresMemory(pg_memoryLimit, pg_sharedBuffer)

        #[3]: Update and save the configuration
        self.__config_DataManager = {**config_loaded,
                                     'print_Update':    print_update,
                                     'print_Warning':   print_warning,
                                     'print_Error':     print_error,
                                     'pg_dbName':       pg_dbName,
                                     'pg_user':         pg_user,
                                     'pg_password':     pg_password,
                                     'pg_directory':    pg_directory,
                                     'pg_memoryLimit':  pg_memoryLimit,
                                     'pg_sharedBuffer': pg_sharedBuffer}
        self.__saveDataManagerConfig()
    
    def __saveDataManagerConfig(self):
        #[1]: Configuration
        config = self.__config_DataManager

        #[2]: Save the reformatted configuration file
        config_dir = os.path.join(self.path_project, 'sys', 'configs', 'live', 'core', 'dmConfig.config')
        try:
            with open(config_dir, 'w') as f:
                json.dump(config, f, indent=4)
        except Exception as e:
            self.__logger(message = (f"An Unexpected Error Occurred While Attempting to Save Data Manager Configuration. User Attention Strongly Advised"
                                     f" * Error:          {e}\n"
                                     f" * Detailed Trace: {traceback.format_exc()}\n"),
                          logType = 'Error', 
                          color   = 'light_red')

    def __logger(self, message, logType, color):
        if not self.__config_DataManager[f'print_{logType}']:
            return
        time_str = datetime.fromtimestamp(time.time()).strftime("%Y/%m/%d %H:%M:%S")
        print(termcolor.colored(f"[DATAMANAGER-{time_str}] {message}", color))
    #Manager Internal Functions END -------------------------------------------------------------------------------------------------------------------------------------------------------------------





    #FAR & FARR Handlers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def __far_updateConfiguration(self, requester, requestID, newConfiguration):
        #[1]: Source Check
        if not self.ipcA.requesterMatches(requester, 'GUI', allowedPrograms = ('live-gui',)):
            return {'result':        True, 
                    'message':       "Invalid Requester!", 
                    'configuration': None}
        
        #[2]: Configuration Update
        config = self.__config_DataManager
        config['print_Update']  = newConfiguration['print_Update']
        config['print_Warning'] = newConfiguration['print_Warning']
        config['print_Error']   = newConfiguration['print_Error']
        self.__saveDataManagerConfig()

        #[3]: Update Announcement
        self.ipcA.sendPRDEDIT(targetProcess = 'GUI', 
                              prdAddress    = 'CONFIGURATION', 
                              prdContent    = config)
        return {'result':        True, 
                'message':       "Configuration Successfully Updated!", 
                'configuration': config}
    #FAR & FARR Handlers END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
