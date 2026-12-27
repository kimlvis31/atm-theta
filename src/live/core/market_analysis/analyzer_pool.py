"""TradeManager-owned Analyzer children and generation-isolated fixed mailboxes."""
import multiprocessing
import os
import queue
import threading
import time

from common.comm.ipc import _MESSAGETYPE_FARR
from common.logs.logger import configureProducer, closeProducer, getLogger

MAX_ANALYZERS = 20
_REQUEST_STRIDE = 1 << 96
_MAILBOX_LOCK_TIMEOUT_S = 0.1
_cpuInferencePending = False
_cpuInferenceLock = threading.Lock()


def prepareCPUInference():
    # Set the policy before any model import without loading Torch in a
    # dedicated-only Analyzer. Local model loading applies the deferred limit.
    global _cpuInferencePending
    os.environ['KMP_BLOCKTIME'] = '0'
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    _cpuInferencePending = True


def configureCPUInference():
    # Applied only inside a fresh Live Analyzer child, before loading any models.
    # Small streaming models run faster without competing OpenMP worker pools.
    os.environ['KMP_BLOCKTIME'] = '0'
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def configurePendingCPUInference():
    global _cpuInferencePending
    with _cpuInferenceLock:
        if _cpuInferencePending:
            configureCPUInference()
            _cpuInferencePending = False


class AnalyzerMailbox:
    def __init__(self, context = None):
        context = context or multiprocessing.get_context('spawn')
        self.queue = context.Queue()
        # One bounded lock guards these raw values. A child's abandoned Value
        # lock must never prevent its owner from stopping the remaining pool.
        self.generation = context.Value('q', 0, lock = False)
        self.active = context.Value('b', False, lock = False)
        self.poisoned = context.Value('b', False, lock = False)
        self.lock = context.RLock()
        self.readerGeneration = None

    def activate(self):
        if not self.lock.acquire(timeout = _MAILBOX_LOCK_TIMEOUT_S):
            self.poisoned.value = True
            raise RuntimeError('Analyzer mailbox lock is unavailable')
        try:
            if self.poisoned.value:
                raise RuntimeError('Analyzer mailbox cannot be safely reused')
            self.generation.value += 1
            self.active.value = True
            return self.generation.value
        finally:
            self.lock.release()

    def deactivate(self):
        if not self.lock.acquire(timeout = _MAILBOX_LOCK_TIMEOUT_S):
            self.active.value = False
            self.poisoned.value = True
            return False
        try:
            self.active.value = False
            return True
        finally:
            self.lock.release()

    def put(self, message, block = True, timeout = None):
        # Producers never wait behind a reader deserializing a large payload.
        # A racing retirement can only enqueue an old generation, which get
        # discards. It cannot deliver that message to a reused slot.
        generation = self.generation.value
        if not self.active.value or self.poisoned.value:
            return
        # Fetch responses retain their originating request IDs across slot reuse.
        if message[1] == _MESSAGETYPE_FARR and message[2][1] // _REQUEST_STRIDE != generation:
            return
        self.queue.put((generation, message), block, timeout)

    def put_nowait(self, message):
        return self.put(message, False)

    def get(self, block = True, timeout = None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            # Deactivation acquires this same lock before a forced stop. No child
            # can be killed while owning Queue's shared reader lock afterwards.
            acquired = self.lock.acquire(timeout = min(_MAILBOX_LOCK_TIMEOUT_S, max(0, deadline - time.monotonic()))
                                         if deadline is not None else _MAILBOX_LOCK_TIMEOUT_S)
            try:
                expected = self.readerGeneration if self.readerGeneration is not None else self.generation.value
                if acquired and not self.poisoned.value and self.active.value and expected == self.generation.value:
                    try:
                        generation, message = self.queue.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        if generation == expected:
                            return message
                        continue
            finally:
                if acquired:
                    self.lock.release()
            if not block or (deadline is not None and time.monotonic() >= deadline):
                raise queue.Empty
            remaining = 0.1 if deadline is None else min(0.1, max(0, deadline - time.monotonic()))
            if self.active.value:
                # Wait on pipe readability outside both mailbox and Queue read
                # locks. This preserves forced-stop safety without idle polling.
                self.queue._reader.poll(remaining)
            else:
                time.sleep(remaining)

    def get_nowait(self):
        return self.get(False)

    def close(self):
        self.queue.close()

    def cancel_join_thread(self):
        self.queue.cancel_join_thread()


def analyzerProcess(processName, ipcQueues, socketConfig, ready, stop, generation,
                    logQueue = None, logDropped = None, logLevel = 'INFO', inferenceEndpoint = None,
                    diagnosticsChannel = None):
    """Real spawn entrypoint; deliberately independent of live.core.main."""
    if logQueue is not None:
        configureProducer(logQueue, processName, logDropped, logLevel)
    def watchOwner():
        parent = multiprocessing.parent_process()
        while True:
            time.sleep(0.1)
            if parent is not None and not parent.is_alive():
                os._exit(1)
    threading.Thread(target = watchOwner, daemon = True).start()
    # No exiting Analyzer may wait for a feeder to flush into a stopped peer.
    for mailbox in ipcQueues.values():
        mailbox.cancel_join_thread()
    ipcA = None
    try:
        from common import diagnostics
        diagnostics.attach(diagnosticsChannel, processName)
        prepareCPUInference()
        from common.comm import ipc
        from common.comm.core_messaging import CoreIPC
        from live.core.market_analysis.analyzer import Analyzer
        projectPath = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
        mailbox = ipcQueues[processName]
        mailbox.readerGeneration = generation
        rawIPC = ipc.IPCAssistant(processName, ipcQueues, programID = 'live-core',
                                  socketConfig = socketConfig, remoteReady = False)
        base = generation * _REQUEST_STRIDE
        rawIPC.requestIDs_Availables = set(range(base, base + ipc._RID_INITIALAVAILABLES))
        rawIPC.requestIDs_nPrepared = base + ipc._RID_INITIALAVAILABLES
        ipcA = CoreIPC(rawIPC)
        manager = Analyzer(projectPath, ipcA, int(processName[8:]), inferenceEndpoint = inferenceEndpoint)
        ipcA.addFARHandler('TERMINATEMANAGER', manager.terminate,
                          executionThread = ipc._THREADTYPE_MT, immediateResponse = True)
        ipcA.startRemote()
        def watchStop():
            stop.wait()
            manager.terminate('TRADEMANAGER')
        threading.Thread(target = watchStop, daemon = True).start()
        ready.set()
        if not stop.is_set():
            manager.start()
    except BaseException:
        getLogger(__name__).exception('Analyzer process failed')
        raise
    finally:
        try:
            if ipcA is not None:
                if not ipcA.terminate():
                    getLogger(__name__).error('Analyzer IPC shutdown is incomplete')
                ipcA.processFARRs()
        finally:
            if not diagnostics.detach():
                getLogger(__name__).error('Final Analyzer diagnostic aggregate was not confirmed saved')
            if logQueue is not None:
                closeProducer()


class AnalyzerPool:
    def __init__(self, ipcQueues, socketConfig, timeout_s = 60, stopTimeout_s = 3,
                 processTarget = analyzerProcess, logQueue = None, logDropped = None, logLevel = 'INFO',
                 path_project = None, nnaBatchPeriod_ms = 100, nnaBatchMode = 'FIXED', nnaBatchSettings = None):
        self.ipcQueues = ipcQueues
        self.socketConfig = socketConfig
        self.timeout_s = timeout_s
        self.stopTimeout_s = stopTimeout_s
        self.processTarget = processTarget
        self.children = {}
        self.pending = None
        self.context = multiprocessing.get_context('spawn')
        self.ipcA = None
        self.purges = {}
        self.logParams = {} if logQueue is None else {'logQueue': logQueue, 'logDropped': logDropped, 'logLevel': logLevel}
        from common import diagnostics
        self.diagnosticsChannel = diagnostics.channel()
        self.inferenceService = None
        if path_project is not None:
            from common.neural_networks.inference_service import InferenceService
            if nnaBatchSettings is None and nnaBatchMode == 'FIXED':
                self.inferenceService = InferenceService(path_project, period_ms = nnaBatchPeriod_ms)
            else:
                self.inferenceService = InferenceService(path_project, period_ms = nnaBatchPeriod_ms,
                                                         batch_mode = nnaBatchMode,
                                                         batch_settings = nnaBatchSettings)

    def setIPC(self, ipcA):
        self.ipcA = ipcA

    def _purge(self, name):
        state = self.purges.get(name)
        if state is not None:
            if state['waiting'] and time.monotonic() >= state['deadline']:
                state['error'] = f'Analyzer subscription cleanup timed out for {name}'
                for target in tuple(state['waiting']):
                    requestID = state['requests'].pop(target, None)
                    if requestID is not None:
                        self.ipcA.cancelFAR(requestID)
                state['waiting'].clear()
            return state
        state = {'waiting': set(), 'requests': {}, 'error': None, 'deadline': time.monotonic() + self.timeout_s}
        self.purges[name] = state
        if self.ipcA is None:
            return state
        state['waiting'] = {'BINANCEAPI', 'DATAMANAGER'}
        def onCleanup(requester, requestID, result):
            if requester not in state['waiting']:
                return
            if not isinstance(result, dict) or result.get('result') is not True:
                state['error'] = f'Analyzer subscription cleanup failed for {name}: {requester}'
            state['waiting'].discard(requester)
            state['requests'].pop(requester, None)
        for target in tuple(state['waiting']):
            try:
                requestID = self.ipcA.sendFAR(targetProcess = target,
                                             functionID = 'cleanupAnalyzerSubscriptions',
                                             functionParams = {'analyzerProcess': name},
                                             farrHandler = onCleanup)
                if requestID is None:
                    state['error'] = f'Analyzer subscription cleanup could not be sent for {name}: {target}'
                    state['waiting'].discard(target)
                elif target in state['waiting']:
                    state['requests'][target] = requestID
            except Exception as error:
                state['error'] = str(error)
                state['waiting'].discard(target)
        return state

    @property
    def names(self):
        return sorted((name for name, child in self.children.items() if child['process'].is_alive()), key = lambda name: int(name[8:]))

    @property
    def actualCount(self):
        return len(self.names)

    def _spawn(self, name):
        mailbox = self.ipcQueues[name]
        purge = self.purges.get(name)
        if purge is not None:
            if purge['waiting'] or purge['error'] is not None:
                raise RuntimeError(f'Analyzer subscription cleanup is incomplete for {name}')
            del self.purges[name]
        process = None
        try:
            generation = mailbox.activate()
            ready, stop = self.context.Event(), self.context.Event()
            parameters = self.logParams.copy()
            # Test/custom process targets retain their established signature.
            if self.processTarget is analyzerProcess and self.diagnosticsChannel is not None:
                parameters['diagnosticsChannel'] = self.diagnosticsChannel
            if self.inferenceService is not None:
                parameters['inferenceEndpoint'] = self.inferenceService.endpoint(int(name[8:]))
            process = self.context.Process(target = self.processTarget,
                                          args = (name, self.ipcQueues, self.socketConfig, ready, stop, generation),
                                          kwargs = parameters,
                                          name = name)
            self.children[name] = {'process': process, 'ready': ready, 'stop': stop}
            process.start()
        except BaseException:
            mailbox.deactivate()
            if process is None or process.pid is None:
                self.children.pop(name, None)
                if process is not None:
                    process.close()
            # A partially successful start remains tracked for rollback.
            raise

    def start(self, analyzerProcessNames):
        names = list(analyzerProcessNames)
        if names != [f'ANALYZER{index}' for index in range(len(names))] or not 1 <= len(names) <= MAX_ANALYZERS:
            raise ValueError('Analyzer names must be contiguous slots within 1..20')
        results = []
        self.resize(len(names), results.append)
        while not results:
            self.process()
            time.sleep(0.01)
        if not results[0]['result']:
            raise RuntimeError(results[0]['message'])
        return results[0]

    def resize(self, count, onComplete):
        if self.pending is not None:
            onComplete({'result': False, 'message': 'Analyzer resize is already in progress', 'nAnalyzers': self.actualCount})
            return
        if type(count) is not int or not 1 <= count <= MAX_ANALYZERS:
            onComplete({'result': False, 'message': 'Analyzer count must be an integer within 1..20', 'nAnalyzers': self.actualCount})
            return
        target = {f'ANALYZER{index}' for index in range(count)}
        if any(name in target and not child['process'].is_alive() for name, child in self.children.items()):
            onComplete({'result': False, 'message': 'An existing Analyzer has exited unexpectedly', 'nAnalyzers': self.actualCount})
            return
        if any((state['waiting'] or state['error'] is not None) and not (name in self.children and name not in target)
               for name, state in self.purges.items()):
            onComplete({'result': False, 'message': 'Analyzer subscription cleanup is incomplete', 'nAnalyzers': self.actualCount})
            return
        added = sorted(target - set(self.children))
        removed = sorted(set(self.children) - target)
        self.pending = {'added': added, 'removed': removed, 'callback': onComplete,
                        'deadline': time.monotonic() + self.timeout_s, 'phase': 'starting', 'error': None,
                        'toSpawn': list(added), 'target': target, 'retired': []}
        try:
            if removed:
                self._stop(removed)
                self.pending['phase'] = 'stopping'
                self.pending['deadline'] = time.monotonic() + self.stopTimeout_s
        except Exception as error:
            self._rollback(str(error))

    def _stop(self, names):
        for name in names:
            self.ipcQueues[name].deactivate()
            if name in self.children and self.children[name]['process'].is_alive():
                self.children[name]['stop'].set()

    def _rollback(self, message):
        self.pending['error'] = message
        self.pending['removed'] = [name for name in self.pending['added'] if name in self.children]
        self._stop(self.pending['removed'])
        self.pending['phase'] = 'stopping'
        self.pending['deadline'] = time.monotonic() + self.stopTimeout_s

    def process(self):
        if self.inferenceService is not None:
            self.inferenceService.poll()
        for name in tuple(self.purges):
            self._purge(name)
        pending = self.pending
        if pending is None:
            for name, child in self.children.items():
                if not child['process'].is_alive() and not child.get('reaped'):
                    self.ipcQueues[name].deactivate()
                    self._drain(name)
                    child['reaped'] = True
                    self._purge(name)
                elif child.get('reaped'):
                    self._purge(name)
            return
        if pending['phase'] == 'starting':
            if time.monotonic() >= pending['deadline']:
                self._rollback('Analyzer startup timed out')
                return
            if pending['toSpawn']:
                try:
                    self._spawn(pending['toSpawn'].pop(0))
                except Exception as error:
                    self._rollback(str(error))
                return
            children = [self.children[name] for name in pending['added']]
            if any(not child['process'].is_alive() for child in self.children.values()):
                for name, child in self.children.items():
                    if not child['process'].is_alive():
                        self.ipcQueues[name].deactivate()
                self._rollback('Analyzer exited during startup')
                return
            if not all(child['ready'].is_set() for child in children):
                if time.monotonic() >= pending['deadline']:
                    self._rollback('Analyzer startup timed out')
                return
        else:
            for name in list(pending['removed']):
                child = self.children[name]
                process = child['process']
                if process.is_alive() and time.monotonic() >= pending['deadline']:
                    if not child.get('terminated'):
                        process.terminate()
                        child['terminated'] = time.monotonic()
                    elif time.monotonic() - child['terminated'] >= self.stopTimeout_s:
                        process.kill()
                if not process.is_alive():
                    process.join(0)
                    process.close()
                    del self.children[name]
                    self._drain(name)
                    # Added children have not been published to the manager;
                    # failed growth cannot have committed subscriptions.
                    if not (pending['error'] is not None and name in pending['added']):
                        self._purge(name)
                        pending['retired'].append(name)
                    pending['removed'].remove(name)
            if pending['removed']:
                return
            for name in pending['retired']:
                purge = self._purge(name)
                if purge['error'] is not None:
                    pending['error'] = pending['error'] or purge['error']
                elif purge['waiting']:
                    return
        if pending['error'] is None and set(self.names) != pending['target']:
            pending['error'] = 'Analyzer survivor set does not match the requested slots'
        self.pending = None
        pending['callback']({'result': pending['error'] is None,
                             'message': pending['error'] or 'Analyzer process count updated',
                             'nAnalyzers': self.actualCount})

    def _drain(self, name, timeout_s = None):
        mailbox = self.ipcQueues[name]
        if mailbox.poisoned.value:
            return False
        finished = threading.Event()
        def drain():
            try:
                while True:
                    try:
                        mailbox.queue.get_nowait()
                    except queue.Empty:
                        return
            except (EOFError, OSError, ValueError):
                mailbox.poisoned.value = True
            finally:
                finished.set()
        # Queue.get_nowait() may still block in recv_bytes after a partial write.
        # A dead child can also leave Queue's reader lock acquired permanently.
        threading.Thread(target = drain, daemon = True).start()
        if not finished.wait(self.stopTimeout_s if timeout_s is None else timeout_s):
            mailbox.poisoned.value = True
            return False
        return not mailbox.poisoned.value

    def close(self):
        # Shutdown owns every child, including a partially initialized resize.
        self.pending = None
        for mailbox in self.ipcQueues.values():
            if isinstance(mailbox, AnalyzerMailbox):
                mailbox.cancel_join_thread()
        if self.ipcA is not None:
            for state in self.purges.values():
                for requestID in state['requests'].values():
                    self.ipcA.cancelFAR(requestID)
        self._stop(list(self.children))
        diagnosticGrace = self.diagnosticsChannel.settings['shutdownTimeout_s'] if self.diagnosticsChannel is not None else 0
        deadline = time.monotonic() + self.stopTimeout_s + diagnosticGrace
        for child in self.children.values():
            child['process'].join(max(0, deadline - time.monotonic()))
        for child in self.children.values():
            process = child['process']
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + self.stopTimeout_s
        for child in self.children.values():
            process = child['process']
            process.join(max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
        deadline = time.monotonic() + self.stopTimeout_s
        for child in self.children.values():
            process = child['process']
            process.join(max(0, deadline - time.monotonic()))
            if not process.is_alive():
                process.close()
        deadline = time.monotonic() + self.stopTimeout_s
        for name in self.children:
            self._drain(name, max(0, deadline - time.monotonic()))
        self.children.clear()
        if self.inferenceService is not None:
            self.inferenceService.close()
