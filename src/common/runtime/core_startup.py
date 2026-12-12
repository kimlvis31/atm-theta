import time


def waitForManager(ipcA, processName, process, timeout_s = 120.0):
    #[1]: A failed child must not leave its parent waiting for a readiness signal.
    deadline = time.monotonic() + timeout_s
    while ipcA.getPRD(processName = processName, prdAddress = '_MANAGERINITIALIZED') != True:
        if process.exitcode is not None or not process.is_alive():
            raise RuntimeError(f"Process '{processName}' exited during initialization (PID: {process.pid}, exit code: {process.exitcode})")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Process '{processName}' did not initialize within {timeout_s:g} seconds (PID: {process.pid})")
        time.sleep(0.01)
    ipcA.removePRD(targetProcess = processName, prdAddress = '_MANAGERINITIALIZED')


def cleanupProcesses(processes, timeout_s = 2.0):
    #[1]: Only the child Process objects created by this core are eligible.
    children = [process for process in processes.values() if process.pid is not None]
    deadline = time.monotonic() + timeout_s
    for process in children:
        process.join(timeout = max(deadline - time.monotonic(), 0.0))

    #[2]: Uninitialized children cannot handle manager termination RPCs yet.
    for process in children:
        if process.is_alive():
            process.terminate()
    for process in children:
        process.join(timeout = timeout_s)
