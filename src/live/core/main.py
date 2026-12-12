import os
import sys

#Paths
path_SRC     = os.path.dirname(os.path.realpath(__file__))
path_PROJECT = os.path.abspath(os.path.join(path_SRC, '..', '..', '..'))
path_DRIVE   = path_PROJECT.split("\\")[0]
for module_dir in (path_SRC, path_PROJECT, os.path.join(path_PROJECT, 'sys'),
                   os.path.join(path_PROJECT, 'src'), os.path.join(path_PROJECT, 'src', 'common')):
    if module_dir not in sys.path:
        sys.path.insert(1, module_dir)

#ATM Modules
import multiprocessing.shared_memory
from common.comm import ipc
from common.program_config import loadProgramConfig
from common.comm.core_messaging import CoreIPC
from common.runtime.core_startup import waitForManager, cleanupProcesses
from common.runtime.loader import loadTradeManager
from live.core.market_analysis.analyzer_pool import AnalyzerPool, AnalyzerMailbox, MAX_ANALYZERS
from live.core.exchange import binance_api
from live.core.market_data import data_manager

#Python Modules
import multiprocessing
import time
import termcolor
import psutil
import shutil
import colorama
from datetime import datetime, timedelta, timezone

#ATM Constants
_PROGRAM_ID = 'live-core'
_PROCESSES_SUBS = ['DATAMANAGER', 'BINANCEAPI', 'TRADEMANAGER']
_SYSREQ_MINPROCESSORTHREADS  = 8
_SYSREQ_MINTOTALMEMORY_GB    = 12.00
_SYSREQ_MINTOTALDISKSPACE_GB = 256.00
_SYSREQ_MINFREEDISKSPACE_GB  = 64.00
_IPC_THREADTYPE_MT = ipc._THREADTYPE_MT
_IPC_THREADTYPE_AT = ipc._THREADTYPE_AT

#PROCESSES ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def managerProcess(processType, ipc_Queues, socketConfig, analyzerProcesses):
    ipcA = CoreIPC(ipc.IPCAssistant(processType, ipc_Queues, programID = _PROGRAM_ID, socketConfig = socketConfig, remoteReady = False))
    analyzerPool = None
    try:
        #Wait until manager initialization command is given by MAIN
        while (ipcA.getPRD('MAIN', '_INITIALIZEMANAGER') != True): time.sleep(0.001)
        ipcA.removePRD(targetProcess = 'MAIN', prdAddress = '_INITIALIZEMANAGER')
        #Initialize the process manager
        if   (processType == 'DATAMANAGER'):          manager = data_manager.DataManager(path_PROJECT, ipcA, recipientProcesses = tuple(name for name in ipc_Queues if not name.startswith('ANALYZER')))
        elif (processType == 'BINANCEAPI'):           manager = binance_api.BinanceAPIManager(path_PROJECT,              ipcA)
        elif (processType == 'TRADEMANAGER'):
            analyzerPool = AnalyzerPool(ipc_Queues, socketConfig)
            analyzerPool.setIPC(ipcA)
            manager = loadTradeManager(_PROGRAM_ID)(path_PROJECT, ipcA, analyzerProcesses, analyzerPool = analyzerPool)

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
        if analyzerPool is not None:
            analyzerPool.close()
        ipcA.terminate()
        ipcA.processFARRs()
#PROCESSES END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



#MAIN -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def far_terminateProgram(*functionParams):
    global ipcA
    global continueLoop
    for processName   in _PROCESSES_SUBS:       ipcA.sendFAR(targetProcess = processName,   functionID = 'TERMINATEMANAGER', functionParams = None, farrHandler = None)
    ipcA.terminate()
    ipcA.processFARRs()
    continueLoop = False

#'__main__' Function
if __name__ == "__main__":
    programConfig = loadProgramConfig(path_PROJECT, _PROGRAM_ID)
    nAnalyzers = max(1, min(MAX_ANALYZERS, int(programConfig['nAnalyzers'])))
    _PROCESSES_ANALYZERS  = [f"ANALYZER{analyzerIndex}"   for analyzerIndex  in range (0, nAnalyzers)]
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
            print(f" * {len(_PROCESSES_ANALYZERS)} Analyzers are to be initialized")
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
        for index in range(MAX_ANALYZERS):
            ipc_Queues[f'ANALYZER{index}'] = AnalyzerMailbox()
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
        managerParams = {'socketConfig': programConfig['IPC'], 'analyzerProcesses': _PROCESSES_ANALYZERS}
        for processName in _PROCESSES_SUBS:
            process = multiprocessing.Process(target = managerProcess, args = (processName, ipc_Queues), kwargs = managerParams)
            process.start()
            processes[processName] = process
            print(f" * {processName} Process Generated <PID: {process.pid}>")

        #Completion Comment
        print(termcolor.colored("[3/4] Processes Generation and Start Complete!", 'light_green'))
    except Exception as e:
        print(termcolor.colored("[3/4] An unexpected error while attempting to generate and start processes\n *", 'red'), termcolor.colored(e, 'red'))
        ipcA.terminate()
        cleanupProcesses(processes)
        if programIDMemory is not None:
            programIDMemory.close()
            programIDMemory.unlink()
        sys.exit(1)

    #[4/4]Initialize Generation & Start
    try:
        print(termcolor.colored("\n[4/4] Initializing Process Managers...", 'green'))
        #Send manager initialization command via PRD and wait until it completes
        for processName in _PROCESSES_SUBS:
            ipcA.sendPRDEDIT(targetProcess = processName, prdAddress = '_INITIALIZEMANAGER', prdContent = True)
            waitForManager(ipcA, processName, processes[processName])
            print(f" * Process Manager '{processName}' Initialized")
        #Completion Comment
        print(termcolor.colored("[4/4] Process Managers Initialization Complete!", 'light_green'))
    except Exception as e:
        print(termcolor.colored("[4/4] An unexpected error while attempting to initialize process managers\n *", 'red'), termcolor.colored(e, 'red'))
        ipcA.terminate()
        cleanupProcesses(processes)
        if programIDMemory is not None:
            programIDMemory.close()
            programIDMemory.unlink()
        sys.exit(1)

    print(termcolor.colored("\n< *** PROGRAM START *** >\n", 'light_cyan'))

    #Send Process Loop Start command and set process termination variable via PRD
    for processName   in _PROCESSES_SUBS:       ipcA.sendPRDEDIT(targetProcess = processName,   prdAddress = '_STARTPROCESSLOOP', prdContent = True)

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
    for ipcQueue in ipc_Queues.values():
        ipcQueue.cancel_join_thread()
    deadline = time.monotonic() + 15
    for processName in ('TRADEMANAGER', 'DATAMANAGER', 'BINANCEAPI'):
        processes[processName].join(max(0, deadline - time.monotonic()))
    cleanupProcesses(processes)
    for processName, process in processes.items():
        if process.is_alive():
            process.kill()
            process.join(2)
        if process.is_alive():
            print(f" * Process '{processName}' Could Not Be Stopped")
        else:
            print(f" * Process '{processName}' Terminated")
    for ipcQueue in ipc_Queues.values():
        ipcQueue.close()
    print(termcolor.colored("<Program Terminated!>", 'cyan'))
    exit()
#MAIN END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
