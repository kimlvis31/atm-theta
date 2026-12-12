"""TradeManager-owned Analyzer children and generation-isolated fixed mailboxes."""
import multiprocessing
import os
import queue
import threading
import time

from common.comm.ipc import _MESSAGETYPE_FARR

MAX_ANALYZERS = 20
_REQUEST_STRIDE = 1 << 96


class AnalyzerMailbox:
    def __init__(self, context = None):
        context = context or multiprocessing.get_context('spawn')
        self.queue = context.Queue()
        self.generation = context.Value('q', 0)
        self.active = context.Value('b', False)
        self.lock = context.RLock()
        self.readerGeneration = None

    def activate(self):
        with self.lock:
            self.generation.value += 1
            self.active.value = True
            return self.generation.value

    def deactivate(self):
        with self.lock:
            self.active.value = False

    def put(self, message, block = True, timeout = None):
        with self.lock:
            if not self.active.value:
                return
            generation = self.generation.value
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
            with self.lock:
                expected = self.readerGeneration if self.readerGeneration is not None else self.generation.value
                if self.active.value and expected == self.generation.value:
                    try:
                        generation, message = self.queue.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        if generation == expected:
                            return message
                        continue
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


def analyzerProcess(processName, ipcQueues, socketConfig, ready, stop, generation):
    """Real spawn entrypoint; deliberately independent of live.core.main."""
    def watchOwner():
        parent = multiprocessing.parent_process()
        while True:
            time.sleep(0.1)
            if parent is not None and not parent.is_alive():
                os._exit(1)
    threading.Thread(target = watchOwner, daemon = True).start()
    ipcA = None
    try:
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
        manager = Analyzer(projectPath, ipcA, int(processName[8:]))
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
    finally:
        if ipcA is not None:
            ipcA.terminate()
            ipcA.processFARRs()


class AnalyzerPool:
    def __init__(self, ipcQueues, socketConfig, timeout_s = 60, stopTimeout_s = 3,
                 processTarget = analyzerProcess):
        self.ipcQueues = ipcQueues
        self.socketConfig = socketConfig
        self.timeout_s = timeout_s
        self.stopTimeout_s = stopTimeout_s
        self.processTarget = processTarget
        self.children = {}
        self.pending = None
        self.context = multiprocessing.get_context('spawn')

    @property
    def names(self):
        return sorted((name for name, child in self.children.items() if child['process'].is_alive()), key = lambda name: int(name[8:]))

    @property
    def actualCount(self):
        return len(self.names)

    def _spawn(self, name):
        mailbox = self.ipcQueues[name]
        process = None
        try:
            generation = mailbox.activate()
            ready, stop = self.context.Event(), self.context.Event()
            process = self.context.Process(target = self.processTarget,
                                          args = (name, self.ipcQueues, self.socketConfig, ready, stop, generation),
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
        if any(not child['process'].is_alive() for child in self.children.values()):
            onComplete({'result': False, 'message': 'An existing Analyzer has exited unexpectedly', 'nAnalyzers': self.actualCount})
            return
        target = {f'ANALYZER{index}' for index in range(count)}
        added = sorted(target - set(self.children))
        removed = sorted(set(self.children) - target)
        self.pending = {'added': added, 'removed': removed, 'callback': onComplete,
                        'deadline': time.monotonic() + self.timeout_s, 'phase': 'starting', 'error': None,
                        'toSpawn': list(added)}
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
            if name in self.children:
                self.children[name]['stop'].set()

    def _rollback(self, message):
        self.pending['error'] = message
        self.pending['removed'] = [name for name in self.pending['added'] if name in self.children]
        self._stop(self.pending['removed'])
        self.pending['phase'] = 'stopping'
        self.pending['deadline'] = time.monotonic() + self.stopTimeout_s

    def process(self):
        pending = self.pending
        if pending is None:
            for name, child in self.children.items():
                if not child['process'].is_alive() and not child.get('reaped'):
                    self.ipcQueues[name].deactivate()
                    self._drain(name)
                    child['reaped'] = True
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
                    pending['removed'].remove(name)
            if pending['removed']:
                return
        self.pending = None
        pending['callback']({'result': pending['error'] is None,
                             'message': pending['error'] or 'Analyzer process count updated',
                             'nAnalyzers': self.actualCount})

    def _drain(self, name):
        mailbox = self.ipcQueues[name]
        while True:
            try:
                mailbox.queue.get_nowait()
            except queue.Empty:
                return

    def close(self):
        # Shutdown owns every child, including a partially initialized resize.
        self.pending = None
        self._stop(list(self.children))
        deadline = time.monotonic() + self.stopTimeout_s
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
        for name in self.children:
            self._drain(name)
        self.children.clear()
