import time
import threading

SAVE_ACCEPTED = 0
SAVE_COMPLETED = 1
SAVE_FAILED = 2
SAVE_WORKER_FAULT = 3
SAVE_CLOSING = 4
SAVE_ACCEPTING = 5
SAVE_STATE_SIZE = 6
TRANSFER_DRAINING = 1
TRANSFER_FLUSHED = 2
TRANSFER_FAILED = 3


class SaveProgress:
    """Worker-local accounting over a lock-free, parent-readable shared array."""
    def __init__(self, state = None):
        self.state = state
        self.lock = threading.Lock()

    def accept(self):
        if self.state is not None:
            with self.lock:
                self.state[SAVE_ACCEPTING] = 1
                try:
                    if self.state[SAVE_CLOSING]:
                        raise RuntimeError('Research storage is closing; new writes are no longer accepted')
                    self.state[SAVE_ACCEPTED] += 1
                finally:
                    self.state[SAVE_ACCEPTING] = 0

    def finish(self, success):
        if self.state is not None:
            with self.lock:
                if not success:
                    self.state[SAVE_FAILED] += 1
                # Publish completion after the outcome so MAIN cannot report
                # success while the corresponding failure is still invisible.
                self.state[SAVE_COMPLETED] += 1

    def failWorker(self):
        if self.state is not None:
            with self.lock:
                self.state[SAVE_WORKER_FAULT] = 1


class SaveShutdownMonitor:
    """Protect accepted Research writes, without waiting for whole research jobs."""
    labels = {'SIMULATIONMANAGER': 'simulation .bin', 'TRADEMANAGER': 'model SQLite'}

    def __init__(self, processes, states, notify, clock = time.monotonic, transfers = None):
        self.processes = processes
        self.states = states
        self.notify = notify
        self.clock = clock
        self.started = clock()
        self.failureCounts = {name: state[SAVE_FAILED] for name, state in states.items()}
        self.initialCompleted = {name: state[SAVE_COMPLETED] for name, state in states.items()}
        self.initialFailed = dict(self.failureCounts)
        self.waiting = set()
        self.lastReports = {}
        self.faults = set()
        self.transfers = transfers or {}
        self.transferWaiting = set()

    def poll(self):
        protected = set()
        now = self.clock()
        elapsed = now - self.started
        for name, state in self.states.items():
            accepting = state[SAVE_ACCEPTING]
            accepted, completed, failed, fault = tuple(state[:SAVE_WORKER_FAULT + 1])
            pending = max(0, accepted - completed)
            process = self.processes.get(name)
            alive = process is not None and process.pid is not None and process.is_alive()
            label = self.labels[name]
            if (pending or accepting) and (not alive or fault):
                if name not in self.faults:
                    self.notify(f'Research save failed: {label}; {pending} accepted write(s) were not completed '
                                f'after {elapsed:.1f}s (storage worker failed or owner process exited).')
                    self.faults.add(name)
                self.waiting.discard(name)
            elif pending or accepting:
                protected.add(name)
                if name not in self.waiting or now - self.lastReports[name] >= 5:
                    self.notify(f'Waiting for Research saves: {label}; {pending} queued/in-progress write(s), '
                                f'elapsed {elapsed:.1f}s. Shutdown will wait for these writes.')
                    self.lastReports[name] = now
                self.waiting.add(name)
            elif name in self.waiting:
                outcome = 'failed' if failed > self.failureCounts[name] or fault else 'completed successfully'
                self.notify(f'Research saves {outcome}: {label}; elapsed {elapsed:.1f}s, '
                            f'{failed - self.failureCounts[name]} failed write(s).')
                self.waiting.remove(name)
                self.failureCounts[name] = failed
            elif failed > self.failureCounts[name]:
                self.notify(f'Research save failed: {label}; '
                            f'{failed - self.failureCounts[name]} write(s) failed during shutdown (elapsed {elapsed:.1f}s).')
                self.failureCounts[name] = failed
        destination = self.processes.get('SIMULATIONMANAGER')
        destinationAlive = destination is not None and destination.pid is not None and destination.is_alive()
        destinationState = self.states.get('SIMULATIONMANAGER')
        destinationHealthy = destinationState is None or not destinationState[SAVE_WORKER_FAULT]
        for name, transfer in self.transfers.items():
            process = self.processes.get(name)
            alive = process is not None and process.pid is not None and process.is_alive()
            if transfer.value == TRANSFER_DRAINING:
                if alive and destinationAlive and destinationHealthy:
                    protected.add(name)
                    if name not in self.transferWaiting or now - self.lastReports[name] >= 5:
                        self.notify(f'Waiting for Research saves: {name} simulation .bin result transfer; elapsed {elapsed:.1f}s.')
                        self.lastReports[name] = now
                    self.transferWaiting.add(name)
                elif name not in self.faults:
                    self.notify(f'Research save transfer failed/incomplete: {name}; sender or result storage exited/failed '
                                f'after {elapsed:.1f}s.')
                    self.faults.add(name)
                    self.transferWaiting.discard(name)
            elif transfer.value == TRANSFER_FAILED:
                if name not in self.faults:
                    self.notify(f'Research save transfer failed/incomplete: {name}; producer queue could not be flushed '
                                f'after {elapsed:.1f}s.')
                    self.faults.add(name)
                self.transferWaiting.discard(name)
            elif name in self.transferWaiting:
                outcome = 'completed successfully' if transfer.value == TRANSFER_FLUSHED else 'failed/incomplete'
                self.notify(f'Research save transfer {outcome}: {name}; elapsed {elapsed:.1f}s.')
                self.transferWaiting.remove(name)
        return protected

    def freeze(self, name):
        state = self.states.get(name)
        if state is not None:
            # accept() announces its critical section before reading this flag.
            # A pre-existing accept is protected until it publishes its count;
            # a later accept sees the flag and cannot enter the worker queue.
            state[SAVE_CLOSING] = 1

    def summarize(self):
        self.poll()
        elapsed = self.clock() - self.started
        for name, state in self.states.items():
            completed = state[SAVE_COMPLETED] - self.initialCompleted[name]
            failed = state[SAVE_FAILED] - self.initialFailed[name]
            pending = max(0, state[SAVE_ACCEPTED] - state[SAVE_COMPLETED])
            if completed or pending or state[SAVE_WORKER_FAULT]:
                outcome = 'completed successfully' if not failed and not pending and not state[SAVE_WORKER_FAULT] else 'failed/incomplete'
                self.notify(f'Research save shutdown {outcome}: {self.labels[name]}; '
                            f'{completed - failed} successful, {failed} failed, {pending} unfinished write(s), '
                            f'elapsed {elapsed:.1f}s.')


def waitForProcessExit(processes, deadline, saveMonitor = None):
    """Bound ordinary cleanup, extending it only for healthy accepted writes."""
    waiting = {name: process for name, process in processes.items() if process.pid is not None}
    while waiting:
        protected = saveMonitor.poll() if saveMonitor is not None else set()
        now = time.monotonic()
        for name, process in tuple(waiting.items()):
            if not process.is_alive():
                process.join(0)
                del waiting[name]
            elif now >= deadline and name not in protected:
                del waiting[name]
        for process in waiting.values():
            process.join(0.1)
    if saveMonitor is not None:
        saveMonitor.poll()


def cleanupResearchProcesses(processes, saveMonitor, timeout_s = 2.0):
    """Escalate only after closing admission and settling accepted writes."""
    children = {name: process for name, process in processes.items() if process.pid is not None}
    for name, process in children.items():
        if process.is_alive():
            saveMonitor.freeze(name)
    waitForProcessExit(children, time.monotonic(), saveMonitor)
    for name, process in children.items():
        waitForProcessExit({name: process}, time.monotonic(), saveMonitor)
        if process.is_alive():
            process.terminate()
    waitForProcessExit(children, time.monotonic() + timeout_s, saveMonitor)
    for name, process in children.items():
        waitForProcessExit({name: process}, time.monotonic(), saveMonitor)
        if process.is_alive():
            process.kill()
    waitForProcessExit(children, time.monotonic() + timeout_s, saveMonitor)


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
