"""Research-owned simulation results. Binary files contain trusted local Python data only."""
import os
import hashlib
import pickle
import queue
import threading
from pathlib import Path
from common.runtime.core_startup import SaveProgress

_MAGIC   = b'ATMTHETA-SIM\x00'
_VERSION = 1


def writeResult(stream, simulationCode, result, deleted = False):
    stream.write(_MAGIC)
    pickle.dump({'version': _VERSION, 'simulationCode': simulationCode,
                 'deleted': deleted, 'result': result}, stream, protocol = 5)


def readResult(stream):
    if stream.read(len(_MAGIC)) != _MAGIC:
        raise ValueError('Invalid Research simulation result signature')
    record = pickle.load(stream)
    if record.get('version') != _VERSION:
        raise ValueError('Unsupported Research simulation result version')
    return record


class ResultStore:
    def __init__(self, path_project):
        self.path_results = Path(path_project) / 'sys' / 'data' / 'research' / 'core' / 'simulations'

    def resultPath(self, simulationCode):
        # The envelope retains the full code; fixed length filenames also support long Unicode codes.
        digest = hashlib.sha256(simulationCode.encode('utf-8')).hexdigest()
        return self.path_results / ('sim_' + digest + '.bin')

    def descriptions(self):
        descriptions = {}
        for path in self.path_results.glob('sim_*.bin'):
            with path.open('rb') as stream:
                record = readResult(stream)
            code = record['simulationCode']
            if record['deleted']:
                descriptions.pop(code, None)
            else:
                descriptions[code] = {key: value for key, value in record['result'].items()
                                      if key not in ('tradeLogs', 'periodicReports')}
            # Do not keep one full result alive while unpickling the next file.
            del record
        return descriptions

    def save(self, simulationCode, result):
        self.__write(simulationCode, result, False)

    def __write(self, simulationCode, result, deleted):
        self.path_results.mkdir(parents = True, exist_ok = True)
        path = self.resultPath(simulationCode)
        pendingPath = path.with_suffix('.pending')
        try:
            with pendingPath.open('wb') as stream:
                writeResult(stream, simulationCode, result, deleted)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pendingPath, path)
        finally:
            if pendingPath.exists():
                pendingPath.unlink()

    def remove(self, simulationCode):
        # Tombstones preserve deleted-code compatibility for existing binary result records.
        self.__write(simulationCode, None, True)

    def detail(self, simulationCode, dataName):
        if dataName not in ('tradeLogs', 'periodicReports'):
            raise ValueError('Unknown simulation result data')
        path = self.resultPath(simulationCode)
        if path.is_file():
            with path.open('rb') as stream:
                record = readResult(stream)
            if record['deleted']:
                raise KeyError(simulationCode)
            return record['result'][dataName]
        raise KeyError(simulationCode)

    def page(self, simulationCode, dataName, offset, limit):
        from research.core.cli.result_view import resultPage
        with self.resultPath(simulationCode).open('rb') as stream:
            record = readResult(stream)
        if record['deleted'] or record['simulationCode'] != simulationCode:
            raise KeyError(simulationCode)
        return resultPage(record['result'], dataName, offset, limit)


class ResultWorker:
    def __init__(self, path_project, ipcA):
        self.store   = ResultStore(path_project)
        self.ipcA    = ipcA
        self.tasks   = queue.Queue()
        self.thread  = threading.Thread(target = self.__run, name = 'ResearchResults', daemon = False)
        self.stopped = False
        self.__submissionLock = threading.Lock()
        self.__progress = SaveProgress(getattr(ipcA, 'saveProgress', None))
        from common.comm import ipc
        for functionID, handler in (('saveSimulationData', self.__save), ('removeSimulationData', self.__remove),
                                     ('getSimulationResultPage', self.__page),
                                     ('fetchSimulationTradeLogs', self.__tradeLogs), ('fetchSimulationPeriodicReports', self.__reports)):
            ipcA.addFARHandler(functionID, handler, executionThread = ipc._THREADTYPE_MT, immediateResponse = False)

    def start(self):
        try:
            self.thread.start()
        except BaseException:
            self.__abandonPending()
            raise

    def terminate(self):
        with self.__submissionLock:
            if not self.stopped:
                self.stopped = True
                if self.thread.is_alive():
                    self.tasks.put(None)
        if self.thread.is_alive():
            self.thread.join()
        elif self.thread.ident is None:
            self.__abandonPending()

    def __enqueue(self, task):
        with self.__submissionLock:
            if self.stopped:
                return
            writing = task[0] in ('save', 'remove')
            if writing:
                self.__progress.accept()
            try:
                self.tasks.put(task)
            except BaseException:
                if writing:
                    self.__progress.finish(False)
                raise

    def __abandonPending(self):
        with self.__submissionLock:
            self.stopped = True
            self.__progress.failWorker()
            while True:
                try:
                    task = self.tasks.get_nowait()
                except queue.Empty:
                    break
                try:
                    if task is not None and task[0] in ('save', 'remove'):
                        self.__progress.finish(False)
                finally:
                    self.tasks.task_done()

    def __run(self):
        normalExit = False
        try:
            while True:
                task = self.tasks.get()
                try:
                    if task is None:
                        normalExit = True
                        return
                    action, requester, requestID, code, parameters = task
                    response = {'simulationCode': code}
                    success = False
                    try:
                        if action == 'save':
                            self.store.save(code, parameters)
                            response.update(saveResult = True, errorMsg = None)
                        elif action == 'remove':
                            self.store.remove(code)
                            response.update(result = True, errorMsg = None)
                        elif action == 'page':
                            response.update(self.store.page(code, **parameters))
                        else:
                            response.update(result = True, failureType = None)
                            response[action] = self.store.detail(code, action)
                        success = True
                    except Exception as error:
                        if action == 'page':
                            response = {'result': False, 'unavailable': True}
                        else:
                            response.update(result = False, saveResult = False, errorMsg = str(error), failureType = str(error))
                    finally:
                        if action in ('save', 'remove'):
                            self.__progress.finish(success)
                    if requestID is not None:
                        self.ipcA.sendFARR(targetProcess = requester, requestID = requestID, functionResult = response, complete = True)
                finally:
                    # The idle worker waits inside get(); its previous frame
                    # must not retain the complete saved history or page reply.
                    task=None
                    parameters=None
                    response=None
                    self.tasks.task_done()
        finally:
            if not normalExit:
                self.__abandonPending()

    def __save(self, requester, requestID, simulationCode, **parameters):
        if requester.startswith('SIMULATOR') and not self.stopped:
            self.__enqueue(('save', requester, requestID, simulationCode, parameters))

    def __remove(self, requester, simulationCode, requestID = None):
        if (requester == 'SIMULATIONMANAGER' or requester.startswith('SIMULATOR')) and not self.stopped:
            self.__enqueue(('remove', requester, requestID, simulationCode, None))

    def remove(self, simulationCode):
        self.__remove('SIMULATIONMANAGER', simulationCode)

    def __tradeLogs(self, requester, requestID, simulationCode):
        if not self.stopped:
            self.__enqueue(('tradeLogs', requester, requestID, simulationCode, None))

    def __reports(self, requester, requestID, simulationCode):
        if not self.stopped:
            self.__enqueue(('periodicReports', requester, requestID, simulationCode, None))

    def __page(self, requester, requestID, simulationCode, dataName = 'summary', offset = 0, limit = 20):
        if requester != 'MAIN' or self.stopped:
            return
        if (not isinstance(simulationCode, str) or not 1 <= len(simulationCode) <= 1000
                or dataName not in ('summary', 'trades', 'reports', 'analysis')
                or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 20):
            self.ipcA.sendFARR(targetProcess = requester, requestID = requestID,
                               functionResult = {'result': False}, complete = True)
            return
        self.__enqueue(('page', requester, requestID, simulationCode,
                        {'dataName': dataName, 'offset': offset, 'limit': limit}))
