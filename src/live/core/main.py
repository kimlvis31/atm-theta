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
from common.logs.logger import configureProducer, closeProducer, getLogger
from common.logs.writer import CoreLogRuntime
from common import diagnostics
from common.cli.console import CoreConsole
from live.core.market_analysis.analyzer_pool import AnalyzerPool, AnalyzerMailbox, MAX_ANALYZERS
from live.core.exchange import binance_api
from live.core.market_data import data_manager

#Python Modules
import multiprocessing
import signal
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
def managerProcess(processType, ipc_Queues, socketConfig, analyzerProcesses, logQueue = None, logDropped = None, logLevel = 'INFO', diagnosticsChannel = None):
    if logQueue is not None:
        configureProducer(logQueue, processType, logDropped, logLevel)
    ipcA = None
    analyzerPool = None
    try:
        diagnostics.attach(diagnosticsChannel, processType)
        ipcA = CoreIPC(ipc.IPCAssistant(processType, ipc_Queues, programID = _PROGRAM_ID, socketConfig = socketConfig, remoteReady = False))
        #Wait until manager initialization command is given by MAIN
        while (ipcA.getPRD('MAIN', '_INITIALIZEMANAGER') != True): time.sleep(0.001)
        ipcA.removePRD(targetProcess = 'MAIN', prdAddress = '_INITIALIZEMANAGER')
        #Initialize the process manager
        if   (processType == 'DATAMANAGER'):          manager = data_manager.DataManager(path_PROJECT, ipcA, recipientProcesses = tuple(name for name in ipc_Queues if not name.startswith('ANALYZER')))
        elif (processType == 'BINANCEAPI'):           manager = binance_api.BinanceAPIManager(path_PROJECT,              ipcA)
        elif (processType == 'TRADEMANAGER'):
            programConfig = loadProgramConfig(path_PROJECT, _PROGRAM_ID)
            analyzerPool = AnalyzerPool(ipc_Queues, socketConfig, logQueue = logQueue, logDropped = logDropped, logLevel = logLevel,
                                        path_project = path_PROJECT, nnaBatchPeriod_ms = programConfig['nnaBatchPeriod_ms'],
                                        nnaBatchMode = programConfig['nnaBatchMode'],
                                        nnaBatchSettings = programConfig['nnaBatchSettings'])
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
    except BaseException:
        getLogger(__name__).exception('Manager process failed')
        raise
    finally:
        try:
            if analyzerPool is not None:
                analyzerPool.close()
            if ipcA is not None:
                if not ipcA.terminate():
                    getLogger(__name__).error('Manager IPC shutdown is incomplete')
                ipcA.processFARRs()
        finally:
            if not diagnostics.detach():
                getLogger(__name__).error('Final diagnostic aggregate was not confirmed saved')
            if logQueue is not None:
                closeProducer()
#PROCESSES END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



#MAIN -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def far_terminateProgram(*functionParams):
    global ipcA
    global continueLoop
    global ipcStopped
    global console
    continueLoop = False
    if console is not None:
        try:
            console.stopInput()
        except Exception:
            getLogger(__name__).exception('Unable to stop console input before shutdown')
    if ipcStopped:
        return
    for processName   in _PROCESSES_SUBS:       ipcA.sendFAR(targetProcess = processName,   functionID = 'TERMINATEMANAGER', functionParams = None, farrHandler = None)
    ipcStopped = ipcA.terminate()
    ipcA.processFARRs()
    if not ipcStopped:
        getLogger(__name__).error('MAIN IPC shutdown is incomplete; cleanup will retry before releasing resources')

#'__main__' Function
if __name__ == "__main__":
    logRuntime = None
    diagnosticsRuntime = None
    console = None
    ipcA = None
    ipc_Queues = {}
    processes = {}
    programIDMemory = None
    coreStarted = False
    processLoopsStarted = False
    ipcStopped = False
    continueLoop = False
    try:
        multiprocessing.set_start_method('spawn')
        programConfig = loadProgramConfig(path_PROJECT, _PROGRAM_ID)
        nAnalyzers = max(1, min(MAX_ANALYZERS, int(programConfig['nAnalyzers'])))
        _PROCESSES_ANALYZERS  = [f"ANALYZER{analyzerIndex}"   for analyzerIndex  in range (0, nAnalyzers)]
        _SYS_SINGULARAPPLICATIONCHECKMAXATTEMPTS = programConfig['SACMaxAttempts']
        _SYS_SINGULARAPPLICATIONCHECKINTERVAL    = programConfig['SACInterval_s']

        # Acquire the singleton before any writer opens this core's log files.
        t_programStart = time.time()
        saiCheck_nAttempts = 0
        while (saiCheck_nAttempts < _SYS_SINGULARAPPLICATIONCHECKMAXATTEMPTS):
            try:    programIDMemory = multiprocessing.shared_memory.SharedMemory(name = f"ATMTHETA_{_PROGRAM_ID}", create = True, size = 4096); break
            except FileExistsError: saiCheck_nAttempts += 1; time.sleep(_SYS_SINGULARAPPLICATIONCHECKINTERVAL)
        if programIDMemory is None:
            print(termcolor.colored("<AUTO TRADE MACHINE - THETA>", 'light_cyan'))
            print(f"Program Start Time: {datetime.fromtimestamp(t_programStart).strftime("%Y-%m-%d %H:%M")} LOCAL")
            print(f"                    {datetime.fromtimestamp(t_programStart, tz = timezone.utc).strftime("%Y-%m-%d %H:%M")} UTC")
            print(termcolor.colored("The Application is Already Running, Terminating...", 'light_red'))
            exit()
        logRuntime = CoreLogRuntime(path_PROJECT, _PROGRAM_ID, programConfig.get('Logging'))
        logRuntime.start()
        diagnosticsRuntime = diagnostics.start(path_PROJECT, 'live', programConfig.get('diagnostics'))

        #Multiprocessing uses the spawn context selected before log startup.

        #Print out program start time
        print(termcolor.colored("<AUTO TRADE MACHINE - THETA>", 'light_cyan'))
        print(f"Program Start Time: {datetime.fromtimestamp(t_programStart).strftime("%Y-%m-%d %H:%M")} LOCAL")
        print(f"                    {datetime.fromtimestamp(t_programStart, tz = timezone.utc).strftime("%Y-%m-%d %H:%M")} UTC")

        #Console Colorama Initialization
        colorama.init(autoreset = False, strip = False, convert = False)

        #Main Process Loop Control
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
            managerParams = {'socketConfig': programConfig['IPC'], 'analyzerProcesses': _PROCESSES_ANALYZERS,
                             'logQueue': logRuntime.queue, 'logDropped': logRuntime.dropped,
                             'logLevel': programConfig.get('Logging', {}).get('level', 'INFO')}
            if diagnosticsRuntime.channel is not None:
                managerParams['diagnosticsChannel'] = diagnosticsRuntime.channel
            for processName in _PROCESSES_SUBS:
                process = multiprocessing.Process(target = managerProcess, args = (processName, ipc_Queues), kwargs = managerParams, name = processName)
                process.start()
                processes[processName] = process
                print(f" * {processName} Process Generated <PID: {process.pid}>")

            #Completion Comment
            print(termcolor.colored("[3/4] Processes Generation and Start Complete!", 'light_green'))
        except Exception as e:
            print(termcolor.colored("[3/4] An unexpected error while attempting to generate and start processes\n *", 'red'), termcolor.colored(e, 'red'))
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
            sys.exit(1)

        print(termcolor.colored("\n< *** PROGRAM START *** >\n", 'light_cyan'))

        #Send Process Loop Start command and set process termination variable via PRD
        for processName   in _PROCESSES_SUBS:       ipcA.sendPRDEDIT(targetProcess = processName,   prdAddress = '_STARTPROCESSLOOP', prdContent = True)
        processLoopsStarted = True

        try:
            ipcA.startRemote()
        except Exception as e:
            print(termcolor.colored(" * Unable to start IPC socket listener\n *", 'red'), termcolor.colored(e, 'red'))
            raise
        consoleProcesses = dict(processes)
        if diagnosticsRuntime.process is not None:
            consoleProcesses['DIAGNOSTICS'] = diagnosticsRuntime.process
        console = CoreConsole(path_PROJECT, _PROGRAM_ID, programConfig, ipcA, consoleProcesses, far_terminateProgram)
        console.diagnosticsRuntime = diagnosticsRuntime
        console.start()
        coreStarted = True
        while (continueLoop == True):
            ipcA.processFARs()
            ipcA.processFARRs()
            console.process()
            logRuntime.processDiagnostics(console.notify)
            diagnosticsRuntime.poll(console.notify)
            time.sleep(0.001)
    except KeyboardInterrupt:
        if logRuntime is not None:
            getLogger(__name__).info('Shutdown requested by Ctrl+C')
    except SystemExit:
        if not coreStarted and programIDMemory is not None:
            output = logRuntime.consoleMessage if logRuntime is not None else lambda text: print(text, file = sys.__stderr__)
            output(f'{_PROGRAM_ID} startup did not complete. See logs/{_PROGRAM_ID.removesuffix("-core")}/core for details.')
        raise
    except Exception as error:
        if logRuntime is not None:
            getLogger(__name__).exception('Core startup or main loop failed')
            logRuntime.consoleMessage(f'{_PROGRAM_ID} failed: {type(error).__name__}: {error}. See core logs for details.')
        else:
            print(f'{_PROGRAM_ID} startup failed: {type(error).__name__}: {error}', file = sys.__stderr__)
        raise SystemExit(1)
    finally:
        # A second Ctrl+C must not abandon children while they are being reaped.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        resourcesStopped = True
        try:
            if console is not None:
                try:
                    console.stopInput()
                except Exception:
                    getLogger(__name__).exception('Unable to stop console input during cleanup')
            if ipcA is not None and continueLoop:
                try:
                    far_terminateProgram()
                except Exception:
                    getLogger(__name__).exception('Unable to request manager shutdown')
            if processes:
                print(termcolor.colored("<Terminating Program!>", 'cyan'))
                for ipcQueue in ipc_Queues.values():
                    ipcQueue.cancel_join_thread()
                deadline = time.monotonic() + (15 if processLoopsStarted else 0)
                ordered = [name for name in ('TRADEMANAGER', 'DATAMANAGER', 'BINANCEAPI') if name in processes]
                for processName in ordered:
                    process = processes[processName]
                    if process.pid is not None:
                        process.join(max(0, deadline - time.monotonic()))
                cleanupProcesses(processes)
                for processName, process in processes.items():
                    if process.pid is not None and process.is_alive():
                        process.kill()
                        process.join(2)
                    if process.pid is not None and process.is_alive():
                        resourcesStopped = False
                        print(f" * Process '{processName}' Could Not Be Stopped")
                        if logRuntime is not None:
                            logRuntime.consoleMessage(f"Process '{processName}' could not be stopped (PID: {process.pid}).")
                    else:
                        print(f" * Process '{processName}' Terminated")
            if ipcA is not None and not ipcStopped:
                ipcStopped = ipcA.terminate()
                ipcA.processFARRs()
            if ipcA is not None and not ipcStopped:
                resourcesStopped = False
                logRuntime.consoleMessage('MAIN IPC did not stop; its queues and singleton will remain owned until this process exits.')
            if resourcesStopped:
                for ipcQueue in ipc_Queues.values():
                    ipcQueue.cancel_join_thread()
                    ipcQueue.close()
        except Exception as error:
            resourcesStopped = False
            getLogger(__name__).exception('Core resource cleanup failed')
            if logRuntime is not None:
                logRuntime.consoleMessage(f'Core cleanup failed: {type(error).__name__}: {error}')
        finally:
            try:
                if diagnosticsRuntime is not None and not diagnosticsRuntime.close():
                    resourcesStopped = False
                    if logRuntime is not None:
                        logRuntime.consoleMessage(f'Diagnostics shutdown incomplete: {diagnosticsRuntime.status}')
                if logRuntime is not None:
                    writerStopped = False
                    try:
                        writerStopped = logRuntime.shutdown()
                    finally:
                        resourcesStopped = writerStopped and resourcesStopped
            finally:
                if console is not None:
                    try:
                        console.close()
                    except Exception as error:
                        getLogger(__name__).exception('Core console cleanup failed')
                        if logRuntime is not None:
                            logRuntime.consoleMessage(f'Console cleanup failed: {type(error).__name__}: {error}')
                if programIDMemory is not None and resourcesStopped:
                    programIDMemory.close()
                    programIDMemory.unlink()
                if processLoopsStarted:
                    message = '<Program Terminated!>' if resourcesStopped else '<Program shutdown incomplete; final diagnostics or resources unconfirmed>'
                    print(termcolor.colored(message, 'cyan' if resourcesStopped else 'light_red'))
#MAIN END -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
