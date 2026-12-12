import os
import sys

#Paths
path_SRC     = os.path.dirname(os.path.realpath(__file__))
path_PROJECT = os.path.abspath(os.path.join(path_SRC, '..', '..', '..'))
path_DRIVE   = path_PROJECT.split("\\")[0]
for module_dir in (path_SRC, path_PROJECT, os.path.join(path_PROJECT, 'sys'), os.path.join(path_PROJECT, 'src'), os.path.join(path_PROJECT, 'src', 'common')):
    if module_dir not in sys.path:
        sys.path.insert(1, module_dir)

#ATM Modules
import multiprocessing.shared_memory
from common.comm import ipc
from common.program_config import loadProgramConfig
from common.runtime.loader import loadTradeManager
from common.comm.core_messaging import CoreIPC
from common.runtime.core_startup import waitForManager, cleanupProcesses

#Python Modules
import multiprocessing
import time
import termcolor
import psutil
import shutil
import colorama
from datetime import datetime, timedelta, timezone


#ATM Constants
_PROGRAM_ID = 'research-core'
_PROCESSES_SUBS = ['DATAMANAGER', 'TRADEMANAGER', 'SIMULATIONMANAGER']
_SYSREQ_MINPROCESSORTHREADS  = 8
_SYSREQ_MINTOTALMEMORY_GB    = 12.00
_SYSREQ_MINTOTALDISKSPACE_GB = 256.00
_SYSREQ_MINFREEDISKSPACE_GB  = 64.00
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

#PROCESSES ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def managerProcess(processType, ipc_Queues, socketConfig, simulatorProcesses):
    ipcA = CoreIPC(ipc.IPCAssistant(processType, ipc_Queues, programID = _PROGRAM_ID, socketConfig = socketConfig, remoteReady = False))
    try:
        #Wait until manager initialization command is given by MAIN
        while (ipcA.getPRD('MAIN', '_INITIALIZEMANAGER') != True): time.sleep(0.001)
        ipcA.removePRD(targetProcess = 'MAIN', prdAddress = '_INITIALIZEMANAGER')
        #Initialize the process manager
        if processType == 'DATAMANAGER':
            from research.core.market_data.data_manager import DataManager
            manager = DataManager(path_PROJECT, ipcA, recipientProcesses = ['TRADEMANAGER', 'SIMULATIONMANAGER'] + simulatorProcesses)
        elif processType == 'TRADEMANAGER':
            manager = loadTradeManager(_PROGRAM_ID)(path_PROJECT, ipcA)
        elif processType == 'SIMULATIONMANAGER':
            from research.core.simulation.simulation_manager import SimulationManager
            manager = SimulationManager(path_PROJECT, ipcA, simulatorProcesses)
        elif processType.startswith('SIMULATOR'):
            from research.core.simulation.simulator import Simulator
            manager = Simulator(path_PROJECT, ipcA, int(processType[9:]))
        else: raise ValueError(f'Unknown Research process: {processType}')

        #---Register Manager Termination Function
        ipcA.addFARHandler('TERMINATEMANAGER', manager.terminate, executionThread = _IPC_THREADTYPE_MT, immediateResponse = True)

        ipcA.startRemote()
        #Send initialization completion signal via PRD
        ipcA.sendPRDEDIT(targetProcess = 'MAIN', prdAddress = '_MANAGERINITIALIZED', prdContent = True)

        #Wait until process loop start command is given by MAIN
        while (ipcA.getPRD(processName = 'MAIN', prdAddress = '_STARTPROCESSLOOP') != True): time.sleep(0.001)
        ipcA.removePRD(targetProcess = 'MAIN', prdAddress = '_STARTPROCESSLOOP')

        #Start the manager process
        manager.start()

    finally:
        ipcA.terminate()
        ipcA.processFARRs()
#PROCESSES END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



#MAIN -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def far_terminateProgram(*functionParams):
    global ipcA
    global continueLoop
    for processName   in _PROCESSES_SUBS:       ipcA.sendFAR(targetProcess = processName,   functionID = 'TERMINATEMANAGER', functionParams = None, farrHandler = None)
    for simulatorName in _PROCESSES_SIMULATORS: ipcA.sendFAR(targetProcess = simulatorName, functionID = 'TERMINATEMANAGER', functionParams = None, farrHandler = None)
    ipcA.terminate()
    ipcA.processFARRs()
    continueLoop = False

#'__main__' Function
if __name__ == "__main__":
    programConfig = loadProgramConfig(path_PROJECT, _PROGRAM_ID)
    nRem = max((os.cpu_count() or 1) - len(_PROCESSES_SUBS) - 2, 0)
    nSimulators = 1 + min(nRem, programConfig['nSimulators'] - 1)
    _PROCESSES_SIMULATORS = [f"SIMULATOR{simulatorIndex}" for simulatorIndex in range (0, nSimulators)]
    _SYS_SINGULARAPPLICATIONCHECKMAXATTEMPTS = programConfig['SACMaxAttempts']
    _SYS_SINGULARAPPLICATIONCHECKINTERVAL    = programConfig['SACInterval_s']

    #Multiprocessing Start Method Setup
    multiprocessing.set_start_method('spawn')

    #Print out program start time
    t_programStart = time.time()
    print(termcolor.colored("<AUTO TRADE MACHINE - THETA>", 'light_cyan'))
    print(f"Program Start Time: {datetime.fromtimestamp(t_programStart).strftime("%Y-%m-%d %H:%M")} LOCAL")
    print(f"                    {datetime.fromtimestamp(t_programStart, tz = timezone.utc).strftime("%Y-%m-%d %H:%M")} UTC")

    #Console Colorama Initialization
    colorama.init(autoreset = True)

    #Singular Application Instance Check
    saiCheck_nAttempts = 0
    programIDMemory = None
    while (saiCheck_nAttempts < _SYS_SINGULARAPPLICATIONCHECKMAXATTEMPTS):
        try:    programIDMemory = multiprocessing.shared_memory.SharedMemory(name = f"ATMTHETA_{_PROGRAM_ID}", create = True, size = 4096); break
        except: saiCheck_nAttempts += 1; time.sleep(_SYS_SINGULARAPPLICATIONCHECKINTERVAL)
    if (programIDMemory == None): print(termcolor.colored("The Application is Already Running, Terminating...", 'light_red')); exit()

    #Main Process Loop Control
    global continueLoop
    continueLoop = True

    #Verify System Requirements & Read Program Config File
    try:
        print(termcolor.colored("\n[1/4] Verifying System Requirements...", 'green'))
        verified = True

        #Number of Processor Threads
        sys_nProcessorThreads = os.cpu_count()
        cmt = f"Number of Processor Threads: {sys_nProcessorThreads:d} [{_SYSREQ_MINPROCESSORTHREADS:d} <= ?]"
        if (_SYSREQ_MINPROCESSORTHREADS <= sys_nProcessorThreads): print(" *", termcolor.colored("<PASS>", 'light_green'), cmt)
        else:                                                      print(" *", termcolor.colored("<FAIL>", 'light_red'),   cmt); verified = False

        #Memory
        sys_memory = psutil.virtual_memory()
        sys_memory_total_GB = round(sys_memory.total/pow(1024,3), 2)
        cmt = f"Total System Memory: {sys_memory_total_GB:.2f} GB [{_SYSREQ_MINTOTALMEMORY_GB:.2f} GB <= ?]"
        if (_SYSREQ_MINTOTALMEMORY_GB <= sys_memory_total_GB): print(" *", termcolor.colored("<PASS>", 'light_green'), cmt)
        else:                                                  print(" *", termcolor.colored("<FAIL>", 'light_red'),   cmt); verified = False

        #Disk Space
        diskUsage = shutil.disk_usage(path_DRIVE)
        sys_diskSpace_total_GB = round(diskUsage.total/pow(1024,3), 2)
        cmt = f"Total Disk Space: {sys_diskSpace_total_GB:.2f} GB [{_SYSREQ_MINTOTALDISKSPACE_GB:.2f} GB <= ?]"
        if (_SYSREQ_MINTOTALDISKSPACE_GB <= sys_diskSpace_total_GB): print(" *", termcolor.colored("<PASS>", 'light_green'), cmt)
        else:                                                        print(" *", termcolor.colored("<FAIL>", 'light_red'),   cmt); verified = False
        sys_diskSpace_free_GB  = round(diskUsage.free/pow(1024,3), 2)
        cmt = f"Free Disk Space: {sys_diskSpace_free_GB:.2f} GB [{_SYSREQ_MINFREEDISKSPACE_GB:.2f} GB <= ?]"
        if (_SYSREQ_MINFREEDISKSPACE_GB <= sys_diskSpace_free_GB): print(" *", termcolor.colored("<PASS>", 'light_green'), cmt)
        else:                                                      print(" *", termcolor.colored("<FAIL>", 'light_red'),   cmt); verified = False

        if (verified == True):
            print(f" * {len(_PROCESSES_SIMULATORS)} Simulators are to be initialized")
            print(termcolor.colored("[1/4] System Requirements Verification Complete!", 'light_green'))
        else: print(termcolor.colored("[1/4] System Requirements Not Met, Terminating...", 'light_red')); exit()
    except Exception as e: print(termcolor.colored("[1/4] An unexpected error ocurred while attempting to verify system requirements\n *", 'red'), termcolor.colored(e, 'red')); exit()

    #[2/4]: IPC Preparations
    try:
        print(termcolor.colored("\n[2/4] Preparing IPC Connections...", 'green'))
        #Multiprocessing Freeze Support
        multiprocessing.freeze_support()
        print(" * Multiprocessing Freeze Support Successful")
        #IPC Queues Preparation
        ipc_Queues = dict()
        ipc_Queues['MAIN'] = multiprocessing.Queue()
        for process       in _PROCESSES_SUBS:       ipc_Queues[process]       = multiprocessing.Queue()
        for simulatorName in _PROCESSES_SIMULATORS: ipc_Queues[simulatorName] = multiprocessing.Queue()
        print(" * Multiprocessing Queues Generated")
        #MAIN IPC Assistant Initialization
        global ipcA
        ipcA = CoreIPC(ipc.IPCAssistant('MAIN', ipc_Queues, programID = _PROGRAM_ID, socketConfig = programConfig['IPC'], remoteReady = False))
        ipcA.addFARHandler('TERMINATEPROGRAM', far_terminateProgram, executionThread = _IPC_THREADTYPE_MT, immediateResponse = False)
        print(" * MAIN Process IPCA Initialized")
        #Completion Comment
        print(termcolor.colored("[2/4] IPC Connections Preparations Complete!", 'light_green'))
    except Exception as e: print(termcolor.colored("[2/4] An unexpected error ocurred while attempting to prepare IPC connections\n *", 'red'), termcolor.colored(e, 'red')); exit()

    #[3/4]Processes Generation & Start
    try:
        print(termcolor.colored("\n[3/4] Generating and Starting Processes...", 'green'))
        #Processes Generation
        processes = dict()
        managerParams = {'socketConfig': programConfig['IPC'],
                         'simulatorProcesses': _PROCESSES_SIMULATORS}
        for processName in _PROCESSES_SUBS:
            process = multiprocessing.Process(target = managerProcess, args = (processName, ipc_Queues), kwargs = managerParams)
            process.start()
            processes[processName] = process
            print(f" * {processName} Process Generated <PID: {process.pid}>")

        for simulatorName in _PROCESSES_SIMULATORS: 
            process = multiprocessing.Process(target = managerProcess, args = (simulatorName, ipc_Queues), kwargs = managerParams)
            process.start()
            processes[simulatorName] = process
            print(f" * Simulator Process '{simulatorName}' Generated <PID: {process.pid}>")

        #Completion Comment
        print(termcolor.colored("[3/4] Processes Generation and Start Complete!", 'light_green'))
    except Exception as e:
        ipcA.terminate()
        cleanupProcesses(processes)
        programIDMemory.close()
        programIDMemory.unlink()
        print(termcolor.colored(f"[3/4] Unable to start Research processes: {e}", 'red'))
        raise SystemExit(1)

    #[4/4]Initialize Generation & Start
    try:
        print(termcolor.colored("\n[4/4] Initializing Process Managers...", 'green'))
        #Send manager initialization command via PRD and wait until it completes
        for processName in _PROCESSES_SUBS:
            ipcA.sendPRDEDIT(targetProcess = processName, prdAddress = '_INITIALIZEMANAGER', prdContent = True)
            waitForManager(ipcA, processName, processes[processName])
            print(f" * Process Manager '{processName}' Initialized")
        for simulatorName in _PROCESSES_SIMULATORS:
            ipcA.sendPRDEDIT(targetProcess = simulatorName, prdAddress = '_INITIALIZEMANAGER', prdContent = True)
            waitForManager(ipcA, simulatorName, processes[simulatorName])
            print(f" * Simulator Process '{simulatorName}' Initialized")
        #Completion Comment
        print(termcolor.colored("[4/4] Process Managers Initialization Complete!", 'light_green'))
    except Exception as e:
        ipcA.terminate()
        cleanupProcesses(processes)
        programIDMemory.close()
        programIDMemory.unlink()
        print(termcolor.colored(f"[4/4] Unable to initialize Research manager: {e}", 'red'))
        raise SystemExit(1)

    print(termcolor.colored("\n< *** PROGRAM START *** >\n", 'light_cyan'))

    #Send Process Loop Start command and set process termination variable via PRD
    for processName   in _PROCESSES_SUBS:       ipcA.sendPRDEDIT(targetProcess = processName,   prdAddress = '_STARTPROCESSLOOP', prdContent = True)
    for simulatorName in _PROCESSES_SIMULATORS: ipcA.sendPRDEDIT(targetProcess = simulatorName, prdAddress = '_STARTPROCESSLOOP', prdContent = True)

    try:
        ipcA.startRemote()
    except Exception as e:
        print(termcolor.colored(" * Unable to start IPC socket listener\n *", 'red'), termcolor.colored(e, 'red'))
        far_terminateProgram()
    while (continueLoop == True):
        ipcA.processFARs()
        ipcA.processFARRs()
        time.sleep(0.001)

    #Termination
    print(termcolor.colored("<Terminating Program!>", 'cyan'))
    #---Join child processes
    for processName in _PROCESSES_SUBS:
        while (processes[processName].is_alive() == True): time.sleep(0.001)
        print(f" * Process '{processName}' Terminated")
    for simulatorName in _PROCESSES_SIMULATORS:
        while (processes[simulatorName].is_alive() == True): time.sleep(0.001)
        print(f" * Simulator Process '{simulatorName}' Terminated")
    for process in processes.values(): process.join()
    programIDMemory.close()
    programIDMemory.unlink()
    print(termcolor.colored("<Program Terminated!>", 'cyan'))
    exit()
#MAIN END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
